//! espeak-ng's phonemizer, `libespeak-ng.so.1`, opened at run time like the
//! other native libraries. It turns text into the IPA phonemes a Piper voice
//! speaks, as Piper's own piper-phonemize does: sherpa-onnx stopped doing it
//! itself in 2.0. A host points at a copy with [`set_library_path`] and at its
//! data with [`set_data_path`]; otherwise the loader's search path and
//! espeak-ng's own default are used.
//!
//! Needs espeak-ng 1.53 or later, for `espeak_TextToPhonemesWithTerminator`:
//! the punctuation that ended each clause is how a Piper voice knows to pause
//! or ask. espeak-ng keeps its state in globals, so every call holds one lock.

// The C names are CamelCase, and c_api! binds by name.
#![allow(non_snake_case)]

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock, PoisonError};

ari_native::c_api! {
    /// The parts of `speak_lib.h` Ari uses, each field its name without `espeak_`.
    struct Api in "libespeak-ng.so.1", prefix "espeak_" {
        Initialize: fn(c_int, c_int, *const c_char, c_int) -> c_int;
        SetVoiceByName: fn(*const c_char) -> c_int;
        TextToPhonemesWithTerminator: fn(*mut *const c_void, c_int, c_int, *mut c_int) -> *const c_char;
    }
}

// speak_lib.h
const AUDIO_OUTPUT_SYNCHRONOUS: c_int = 2;
const INITIALIZE_DONT_EXIT: c_int = 0x8000;
const CHARS_UTF8: c_int = 1;
const PHONEMES_IPA: c_int = 0x02;
const EE_OK: c_int = 0;

// translate.h: what ended a clause. Piper compares the low 20 bits, which
// leaves out flags such as "a dot after the last word".
const CLAUSE_MASK: c_int = 0x000F_FFFF;
const CLAUSE_INTONATION_COMMA: c_int = 0x0000_1000;
const CLAUSE_INTONATION_QUESTION: c_int = 0x0000_2000;
const CLAUSE_INTONATION_EXCLAMATION: c_int = 0x0000_3000;
const CLAUSE_TYPE_CLAUSE: c_int = 0x0004_0000;
const CLAUSE_TYPE_SENTENCE: c_int = 0x0008_0000;
const CLAUSE_PERIOD: c_int = 40 | CLAUSE_TYPE_SENTENCE;
const CLAUSE_QUESTION: c_int = 40 | CLAUSE_INTONATION_QUESTION | CLAUSE_TYPE_SENTENCE;
const CLAUSE_EXCLAMATION: c_int = 45 | CLAUSE_INTONATION_EXCLAMATION | CLAUSE_TYPE_SENTENCE;
const CLAUSE_COMMA: c_int = 20 | CLAUSE_INTONATION_COMMA | CLAUSE_TYPE_CLAUSE;
const CLAUSE_COLON: c_int = 30 | CLAUSE_TYPE_CLAUSE;
const CLAUSE_SEMICOLON: c_int = 30 | CLAUSE_INTONATION_COMMA | CLAUSE_TYPE_CLAUSE;

static LIBRARY_PATH: OnceLock<PathBuf> = OnceLock::new();
static DATA_PATH: OnceLock<PathBuf> = OnceLock::new();

/// Open the library from `path` instead of the loader's search path. Only the
/// first call counts, and only before the first phonemes; returns whether it took.
pub fn set_library_path(path: PathBuf) -> bool {
    LIBRARY_PATH.set(path).is_ok()
}

/// Read espeak-ng's data from `path`: its `espeak-ng-data` directory, or the
/// directory holding it. As [`set_library_path`], only the first call counts.
pub fn set_data_path(path: PathBuf) -> bool {
    DATA_PATH.set(path).is_ok()
}

struct Espeak {
    api: Api,
    /// The voice selected last, so a voice speaking sentence after sentence
    /// is selected once.
    voice: Option<String>,
}

impl Espeak {
    fn select(&mut self, voice: &str) -> Result<(), String> {
        if self.voice.as_deref() == Some(voice) {
            return Ok(());
        }
        let name = CString::new(voice).map_err(|_| format!("{voice:?} contains a NUL"))?;
        // SAFETY: an initialised espeak-ng and a NUL-terminated name.
        if unsafe { (self.api.SetVoiceByName)(name.as_ptr()) } != EE_OK {
            self.voice = None;
            return Err(format!("espeak-ng has no voice {voice}"));
        }
        self.voice = Some(voice.to_string());
        Ok(())
    }
}

fn espeak() -> Result<&'static Mutex<Espeak>, String> {
    static ESPEAK: OnceLock<Result<Mutex<Espeak>, String>> = OnceLock::new();
    ESPEAK
        .get_or_init(|| {
            let name = LIBRARY_PATH.get().map_or_else(|| "libespeak-ng.so.1".into(), |p| p.as_os_str().to_owned());
            // SAFETY: loading runs the library's initialisers, which have no
            // preconditions.
            let library = unsafe { ari_native::libloading::Library::new(&name) }
                .map_err(|e| format!("can't open {}: {e}", name.to_string_lossy()))?;
            // SAFETY: espeak-ng's C API exports these names with these
            // signatures; a library before 1.53 lacks the last and is refused.
            let api = unsafe { Api::bind(library) }?;
            let data = DATA_PATH
                .get()
                .map(|p| {
                    CString::new(p.to_string_lossy().as_bytes()).map_err(|_| format!("{} contains a NUL", p.display()))
                })
                .transpose()?;
            // SAFETY: a NUL-terminated path, or null for espeak-ng's default.
            // DONT_EXIT keeps missing data from ending the process; it shows
            // instead as no voice to select.
            unsafe {
                (api.Initialize)(
                    AUDIO_OUTPUT_SYNCHRONOUS,
                    0,
                    data.as_ref().map_or(std::ptr::null(), |d| d.as_ptr()),
                    INITIALIZE_DONT_EXIT,
                )
            };
            Ok(Mutex::new(Espeak { api, voice: None }))
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// `text` as `voice` (an espeak-ng voice, as a Piper voice's config names
/// it) says it, a sentence each, the way Piper reads phonemes: IPA, with the
/// punctuation that ended each clause kept, a space after a comma, colon or
/// semicolon, and the `(en)` flags espeak-ng puts round a word of another
/// language taken out. Sentences with nothing to say are left out.
pub fn phonemize(text: &str, voice: &str) -> Result<Vec<String>, String> {
    let text = CString::new(text).map_err(|_| "the text contains a NUL".to_string())?;
    let mut espeak = espeak()?.lock().unwrap_or_else(PoisonError::into_inner);
    espeak.select(voice)?;
    let mut sentences = Vec::new();
    let mut sentence = String::new();
    let mut cursor = text.as_ptr().cast::<c_void>();
    while !cursor.is_null() {
        let mut terminator = 0;
        // SAFETY: `cursor` points into `text`, which outlives the loop;
        // espeak-ng moves it past the clause, or nulls it at the end.
        let clause = unsafe {
            (espeak.api.TextToPhonemesWithTerminator)(&mut cursor, CHARS_UTF8, PHONEMES_IPA, &mut terminator)
        };
        if clause.is_null() {
            // It couldn't read the text, and didn't move on.
            break;
        }
        // SAFETY: NUL-terminated, in espeak-ng's buffer until the next call.
        let clause = unsafe { CStr::from_ptr(clause) }.to_string_lossy();
        push_without_language_flags(&mut sentence, &clause);
        sentence.push_str(match terminator & CLAUSE_MASK {
            CLAUSE_PERIOD => ".",
            CLAUSE_QUESTION => "?",
            CLAUSE_EXCLAMATION => "!",
            CLAUSE_COMMA => ", ",
            CLAUSE_COLON => ": ",
            CLAUSE_SEMICOLON => "; ",
            _ => "",
        });
        if terminator & CLAUSE_TYPE_SENTENCE != 0 {
            finish(&mut sentences, &mut sentence);
        }
    }
    finish(&mut sentences, &mut sentence);
    Ok(sentences)
}

/// `clause` onto `sentence`, without the `(lang)` flags.
fn push_without_language_flags(sentence: &mut String, clause: &str) {
    let mut in_flag = false;
    for c in clause.chars() {
        match c {
            '(' => in_flag = true,
            ')' if in_flag => in_flag = false,
            _ if !in_flag => sentence.push(c),
            _ => {}
        }
    }
}

fn finish(sentences: &mut Vec<String>, sentence: &mut String) {
    let done = std::mem::take(sentence);
    let done = done.trim_end();
    if done.chars().any(|c| !c.is_whitespace() && !".?!,:;".contains(c)) {
        sentences.push(done.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_flags_come_out() {
        let mut sentence = String::new();
        push_without_language_flags(&mut sentence, "o kompɾˈato (en)kəmpjˈuːtə(it) nʊˈɔvo");
        assert_eq!(sentence, "o kompɾˈato kəmpjˈuːtə nʊˈɔvo");
    }

    #[test]
    fn a_sentence_of_punctuation_alone_is_left_out() {
        let mut sentences = Vec::new();
        finish(&mut sentences, &mut "!".to_string());
        finish(&mut sentences, &mut ", ".to_string());
        finish(&mut sentences, &mut "jˈɛs. ".to_string());
        assert_eq!(sentences, ["jˈɛs."]);
    }
}
