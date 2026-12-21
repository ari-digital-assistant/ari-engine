//! Whether an on-device model suits a device's memory, and which to
//! recommend. Moved from ari-android's `PhoneMemory.kt` (ari-android#42), so
//! every frontend grades the same way; each says what kind of device it is,
//! since a computer wants more left over than a phone.
//!
//! A model needs its [`LlmModel::runtime_bytes`] while it answers, and the
//! system plus the apps people keep open want some on top: the headroom. A
//! model fits with the comfortable headroom to spare, is tight with the
//! smaller one, and is too big below that.

use crate::llm_models::{self, LlmModel};

const GIB: u64 = 1 << 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryFit {
    Fits,
    Tight,
    TooBig,
}

/// What a kind of device leaves a model, and the memory sizes it's sold in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Device {
    /// Spare memory past the model's own for it to fit comfortably.
    pub fits_headroom: u64,
    /// Spare memory past the model's own below which it's too big.
    pub tight_headroom: u64,
    /// The sizes, in GB, the device is sold with, smallest first.
    pub sold_sizes_gb: &'static [u32],
}

/// Android plus the apps people keep open want 3 to 4 GB on top: a model
/// fits with 3.5 GB to spare and is tight with 2 GB. Below that Android would
/// keep closing other apps, or Ari, to make room for it.
pub const PHONE: Device = Device {
    fits_headroom: 7 * GIB / 2,
    tight_headroom: 2 * GIB,
    sold_sizes_gb: &[2, 3, 4, 6, 8, 10, 12, 16, 18, 20, 24, 32],
};

/// A desktop session with a browser open wants more than a phone: a model
/// fits with 6 GB to spare and is tight with 3 GB, where the computer starts
/// swapping while it answers. Not measured; a first guess (2026-12-20).
pub const COMPUTER: Device = Device {
    fits_headroom: 6 * GIB,
    tight_headroom: 3 * GIB,
    sold_sizes_gb: &[4, 8, 12, 16, 18, 24, 32, 36, 48, 64, 96, 128],
};

impl Device {
    /// The memory the device was sold with, from the total the system
    /// reports, or `None` when that's unknown. Systems report less than the
    /// box says, since the kernel and firmware keep some back, so this rounds
    /// up to the next size the device comes in: 7.2 GB reported is 8 GB.
    pub fn sold_gb(&self, total_bytes: u64) -> Option<u32> {
        if total_bytes == 0 {
            return None;
        }
        let gb = total_bytes as f64 / GIB as f64;
        Some(
            self.sold_sizes_gb
                .iter()
                .copied()
                .find(|&size| f64::from(size) >= gb)
                .unwrap_or(gb.ceil() as u32),
        )
    }

    pub fn fit(&self, model: &LlmModel, gb: u32) -> MemoryFit {
        let memory = u64::from(gb) * GIB;
        if model.runtime_bytes + self.fits_headroom <= memory {
            MemoryFit::Fits
        } else if model.runtime_bytes + self.tight_headroom <= memory {
            MemoryFit::Tight
        } else {
            MemoryFit::TooBig
        }
    }

    /// The smallest device, in GB, that `model` isn't too big for.
    pub fn minimum_gb(&self, model: &LlmModel) -> u32 {
        self.sold_sizes_gb
            .iter()
            .copied()
            .find(|&gb| self.fit(model, gb) != MemoryFit::TooBig)
            .unwrap_or(*self.sold_sizes_gb.last().unwrap_or(&0))
    }

    /// The most capable model that fits comfortably, or `None` when none
    /// does. By tier, not memory: on LiteRT-LM, Small needs more than Medium.
    pub fn recommended(&self, gb: u32) -> Option<LlmModel> {
        llm_models::ALL
            .into_iter()
            .rev()
            .find(|model| self.fit(model, gb) == MemoryFit::Fits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm_models::{LARGE, MEDIUM, SMALL};

    #[test]
    fn reported_memory_rounds_up_to_the_size_on_the_box() {
        // The Pixel 10 Pro Fold's MemTotal: a 16 GB phone reporting 14.5 GB.
        assert_eq!(PHONE.sold_gb(15_153_256 * 1024), Some(16));
        assert_eq!(PHONE.sold_gb(7_200_000_000), Some(8));
        assert_eq!(PHONE.sold_gb(5_600_000_000), Some(6));
        assert_eq!(PHONE.sold_gb(12 * GIB), Some(12));
        assert_eq!(PHONE.sold_gb(63 * GIB + 1), Some(64));
        assert_eq!(PHONE.sold_gb(0), None);
        // A 32 GB laptop reporting 31.1 GiB.
        assert_eq!(COMPUTER.sold_gb(32_617_324 * 1024), Some(32));
    }

    // The figures changed with LiteRT-LM (ari-android#52): it needs 3.1 GB
    // for Large where llama.cpp needed 6.1, so Large now fits the 8 GB Galaxy
    // S22 that ari-android#42 found it crowding, and Medium fits 6 GB.
    #[test]
    fn an_eight_gb_phone_like_the_testers_s22() {
        for model in [SMALL, MEDIUM, LARGE] {
            assert_eq!(PHONE.fit(&model, 8), MemoryFit::Fits, "{}", model.id);
        }
        assert_eq!(PHONE.recommended(8), Some(LARGE));
    }

    #[test]
    fn a_six_gb_phone_gets_medium_not_the_hungrier_small() {
        assert_eq!(PHONE.fit(&SMALL, 6), MemoryFit::Fits);
        assert_eq!(PHONE.fit(&MEDIUM, 6), MemoryFit::Fits);
        assert_eq!(PHONE.fit(&LARGE, 6), MemoryFit::Tight);
        assert_eq!(PHONE.recommended(6), Some(MEDIUM));
    }

    #[test]
    fn smaller_phones() {
        assert_eq!(PHONE.fit(&SMALL, 4), MemoryFit::Tight);
        assert_eq!(PHONE.fit(&MEDIUM, 4), MemoryFit::Tight);
        assert_eq!(PHONE.fit(&LARGE, 4), MemoryFit::TooBig);
        assert_eq!(PHONE.fit(&SMALL, 3), MemoryFit::TooBig);
        assert_eq!(PHONE.recommended(4), None);
    }

    #[test]
    fn big_phones_fit_everything() {
        for model in [SMALL, MEDIUM, LARGE] {
            assert_eq!(PHONE.fit(&model, 12), MemoryFit::Fits, "{}", model.id);
        }
        assert_eq!(PHONE.recommended(16), Some(LARGE));
    }

    #[test]
    fn the_minimum_is_the_smallest_phone_it_is_not_too_big_for() {
        assert_eq!(PHONE.minimum_gb(&SMALL), 4);
        assert_eq!(PHONE.minimum_gb(&MEDIUM), 4);
        assert_eq!(PHONE.minimum_gb(&LARGE), 6);
    }

    #[test]
    fn a_computer_wants_more_to_spare_than_a_phone() {
        // 8 GB: Medium fits, Large would make it swap.
        assert_eq!(COMPUTER.fit(&MEDIUM, 8), MemoryFit::Fits);
        assert_eq!(COMPUTER.fit(&LARGE, 8), MemoryFit::Tight);
        assert_eq!(COMPUTER.recommended(8), Some(MEDIUM));
        // 16 GB and up fit everything.
        assert_eq!(COMPUTER.recommended(16), Some(LARGE));
        assert_eq!(COMPUTER.fit(&SMALL, 4), MemoryFit::TooBig);
        assert_eq!(COMPUTER.minimum_gb(&LARGE), 8);
    }
}
