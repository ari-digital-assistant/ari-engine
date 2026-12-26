//! The on-device assistant's models, one per tier, each a single `.litertlm`
//! or `.task` file that LiteRT-LM runs. Moved from ari-android's
//! `LlmModel.kt`. Each frontend downloads them by their manifest
//! ([`crate::model_manifest`]) and names them in its own words.
//!
//! The ids are stored in settings, so they keep the names they had when every
//! tier was a Q4 GGUF. The manifests are separate from the GGUF ones
//! (`llm-<tier>-latest`), which older versions of Ari still read and would
//! save under the GGUF's name.
//!
//! `runtime_bytes` come from ari-android#52 (2026-11-19): each model loaded by
//! LiteRT-LM 0.19.1 on the CPU (2,048-token context) on a Pixel 10 Pro Fold,
//! answering three questions, with the process's peak resident memory read
//! from /proc, the larger of a first load (which writes the weight cache) and
//! a second. Measure again when the model, its quantisation, the runtime or
//! the context size changes. `installed_bytes` is the same runs' files: each
//! model plus its `.xnnpack_cache`.
//!
//! `speed` and `accuracy` come from the same phone and the 38 questions of
//! ari-android#32, blind-graded: median answer 1.33 s, 1.51 s and 4.27 s, and
//! 31, 35 and 38 right, for Small, Medium and Large.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlmModel {
    pub id: &'static str,
    /// `small`, `medium` or `large`: the built-in assistant's `model_tier`
    /// setting, as `ari_llm::BuiltinTier::parse` reads it. The engine gates
    /// consulting the assistant on it, so the model can change without
    /// reworking the gate.
    pub tier: &'static str,
    /// The download.
    pub total_bytes: u64,
    /// What the tier takes once it has loaded: the file plus the weight cache
    /// LiteRT-LM writes beside it on the CPU, as measured.
    pub installed_bytes: u64,
    /// Peak memory while answering, as measured: the weights, which it reads
    /// in full for every word, plus its working memory.
    pub runtime_bytes: u64,
    pub file_name: &'static str,
    /// Where the file comes from when the manifest can't be had.
    pub download_url: &'static str,
    pub manifest_url: &'static str,
    /// Out of 5, against the other tiers: how quickly it answers and how many
    /// answers it gets right.
    pub speed: u8,
    pub accuracy: u8,
    /// The GGUF an earlier version of Ari downloaded for this tier. Ari can't
    /// run it since llama.cpp went, but it keeps the tier counted as
    /// installed, so the update check offers the tier's own file, and it goes
    /// when that file arrives (ari-android#52).
    pub legacy_file_name: Option<&'static str>,
}

pub const SMALL: LlmModel = LlmModel {
    id: "gemma3-1b-q4",
    tier: "small",
    total_bytes: 1_073_765_715,
    installed_bytes: 2_082_181_331,
    runtime_bytes: 1_745_000_000,
    // The 8-bit build: Google's 4-bit .litertlm of the same model got 20 of
    // 38 answers right against this one's 31 (ari-android#52).
    file_name: "Gemma3-1B-IT_multi-prefill-seq_q8_ekv2048.task",
    // Hugging Face holds it behind Gemma's licence prompt, so the fallback is
    // Ari's copy, whose settings ari-tools' `publish_manifest.py` replaced:
    // LiteRT-LM built from its public source, as in the F-Droid app, can't
    // read the ones in Google's file.
    download_url: "https://heyari.dev/models/llm/6105fdaa276373bc50490e3b39707a0b1604c43013de4da29feab729d5fbaafc/Gemma3-1B-IT_multi-prefill-seq_q8_ekv2048.task",
    manifest_url: "https://github.com/ari-digital-assistant/ari-tools/releases/download/llm-small-litert-latest/manifest.json",
    speed: 5,
    accuracy: 3,
    legacy_file_name: Some("gemma-3-1b-it-Q4_K_M.gguf"),
};

pub const MEDIUM: LlmModel = LlmModel {
    id: "gemma4-e2b-q4",
    tier: "medium",
    total_bytes: 2_481_831_936,
    installed_bytes: 3_376_560_448,
    runtime_bytes: 1_531_000_000,
    file_name: "gemma-4-E2B-it.litertlm",
    download_url: "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it.litertlm",
    manifest_url: "https://github.com/ari-digital-assistant/ari-tools/releases/download/llm-medium-litert-latest/manifest.json",
    speed: 4,
    accuracy: 4,
    legacy_file_name: Some("gemma-4-E2B-it-Q4_K_M.gguf"),
};

pub const LARGE: LlmModel = LlmModel {
    id: "gemma4-e4b-q4",
    tier: "large",
    total_bytes: 3_486_040_064,
    installed_bytes: 5_869_864_656,
    runtime_bytes: 3_145_000_000,
    file_name: "gemma-4-E4B-it.litertlm",
    download_url: "https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm/resolve/main/gemma-4-E4B-it.litertlm",
    manifest_url: "https://github.com/ari-digital-assistant/ari-tools/releases/download/llm-large-litert-latest/manifest.json",
    speed: 2,
    accuracy: 5,
    legacy_file_name: Some("gemma-4-E4B-it-Q4_K_M.gguf"),
};

/// Every model offered, smallest tier first.
pub const ALL: [LlmModel; 3] = [SMALL, MEDIUM, LARGE];

pub fn by_id(id: &str) -> Option<LlmModel> {
    ALL.into_iter().find(|m| m.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_model_per_tier_smallest_first() {
        assert_eq!(ALL.map(|m| m.tier), ["small", "medium", "large"]);
        assert_eq!(by_id("gemma4-e2b-q4"), Some(MEDIUM));
        assert_eq!(by_id("gemma-4-E2B-it.litertlm"), None);
    }

    #[test]
    fn every_tier_runs_on_litert_and_remembers_its_gguf() {
        for model in ALL {
            assert!(model.file_name.ends_with(".litertlm") || model.file_name.ends_with(".task"), "{}", model.id);
            assert!(model.download_url.ends_with(model.file_name), "{}", model.id);
            assert!(model.manifest_url.contains(&format!("/llm-{}-litert-latest/", model.tier)), "{}", model.id);
            assert!(model.legacy_file_name.is_some_and(|f| f.ends_with(".gguf")), "{}", model.id);
        }
    }
}
