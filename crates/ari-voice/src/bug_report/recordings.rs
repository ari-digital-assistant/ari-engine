//! The recordings a bug report can attach: what the voice session's capture
//! directories hold, and the zip each kind goes up as.
//!
//! The zip is written here, uncompressed: WAV audio barely compresses, and
//! storing it keeps the writer to the few records the format needs.

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use chrono::{DateTime, Datelike, Local, Timelike};

use super::AttachmentKind;
use crate::session::captures::{UTTERANCE_DIR, WAKE_ACCEPTED_DIR, WAKE_REJECTED_DIR, WAKE_SILENT_DIR};

/// How many clips a kind holds, and their audio's size.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Held {
    pub clips: u64,
    pub bytes: u64,
}

/// The capture directories a kind is drawn from, in the order they go into
/// its zip. Empty for the kinds that aren't recordings.
fn dirs(kind: AttachmentKind) -> &'static [&'static str] {
    match kind {
        AttachmentKind::Commands => &[UTTERANCE_DIR],
        AttachmentKind::WakeAudio => &[WAKE_SILENT_DIR, WAKE_REJECTED_DIR, WAKE_ACCEPTED_DIR],
        AttachmentKind::AllAudio => &[UTTERANCE_DIR, WAKE_SILENT_DIR, WAKE_REJECTED_DIR, WAKE_ACCEPTED_DIR],
        _ => &[],
    }
}

/// What `kind` holds under `captures`, counting each clip's audio: its
/// sidecar goes with it but is too small to matter.
pub fn held(captures: &Path, kind: AttachmentKind) -> Held {
    let mut held = Held::default();
    for path in files(captures, kind).iter().filter(|p| p.extension().is_some_and(|x| x == "wav")) {
        held.clips += 1;
        held.bytes += fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    }
    held
}

/// Every clip and sidecar `kind` holds, each directory's in name order.
fn files(captures: &Path, kind: AttachmentKind) -> Vec<PathBuf> {
    let mut all = Vec::new();
    for dir in dirs(kind) {
        let Ok(entries) = fs::read_dir(captures.join(dir)) else { continue };
        let mut found: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
        found.sort();
        all.extend(found);
    }
    all
}

/// Write what `kind` holds under `captures` into a zip at `target`, flat,
/// each file under its own name. Nothing is written when nothing is held:
/// an empty zip would be an attachment of nothing.
pub fn bundle(captures: &Path, kind: AttachmentKind, target: &Path) -> io::Result<()> {
    if dirs(kind).is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{} isn't recordings", kind.wire_name())));
    }
    let files = files(captures, kind);
    if files.is_empty() {
        return Err(io::Error::new(io::ErrorKind::NotFound, format!("no {} recorded", kind.wire_name())));
    }
    write_zip(target, &files)
}

const LOCAL_HEADER: u32 = 0x0403_4b50;
const CENTRAL_HEADER: u32 = 0x0201_4b50;
const END_OF_CENTRAL: u32 = 0x0605_4b50;
/// 2.0: the oldest version that knows folders and stored entries.
const VERSION: u16 = 20;
/// Bit 11: names are UTF-8.
const UTF8_NAMES: u16 = 0x0800;
const STORED: u16 = 0;

fn write_zip(target: &Path, files: &[PathBuf]) -> io::Result<()> {
    let too_big = || io::Error::new(io::ErrorKind::InvalidData, "too much for a zip without zip64");
    let mut out = BufWriter::new(File::create(target)?);
    let mut central = Vec::new();
    let mut offset: u64 = 0;
    for path in files {
        let data = fs::read(path)?;
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let (time, date) = dos_time(fs::metadata(path)?.modified()?);
        let size = u32::try_from(data.len()).map_err(|_| too_big())?;
        let at = u32::try_from(offset).map_err(|_| too_big())?;
        let name_len = u16::try_from(name.len()).map_err(|_| too_big())?;
        let crc = crc32fast::hash(&data);
        let mut entry = Vec::with_capacity(30 + name.len());
        for field in [VERSION, UTF8_NAMES, STORED, time, date] {
            entry.extend(field.to_le_bytes());
        }
        for field in [crc, size, size] {
            entry.extend(field.to_le_bytes());
        }
        entry.extend(name_len.to_le_bytes());
        entry.extend(0u16.to_le_bytes());

        out.write_all(&LOCAL_HEADER.to_le_bytes())?;
        out.write_all(&entry)?;
        out.write_all(name.as_bytes())?;
        out.write_all(&data)?;
        offset += 4 + entry.len() as u64 + name.len() as u64 + data.len() as u64;

        central.extend(CENTRAL_HEADER.to_le_bytes());
        central.extend(VERSION.to_le_bytes());
        central.extend(&entry);
        // No comment, first disk, no attributes.
        for field in [0u16, 0, 0] {
            central.extend(field.to_le_bytes());
        }
        central.extend(0u32.to_le_bytes());
        central.extend(at.to_le_bytes());
        central.extend(name.as_bytes());
    }
    let entries = u16::try_from(files.len()).map_err(|_| too_big())?;
    let central_size = u32::try_from(central.len()).map_err(|_| too_big())?;
    let central_at = u32::try_from(offset).map_err(|_| too_big())?;
    out.write_all(&central)?;
    out.write_all(&END_OF_CENTRAL.to_le_bytes())?;
    for field in [0u16, 0, entries, entries] {
        out.write_all(&field.to_le_bytes())?;
    }
    out.write_all(&central_size.to_le_bytes())?;
    out.write_all(&central_at.to_le_bytes())?;
    out.write_all(&0u16.to_le_bytes())?;
    out.flush()
}

/// A file's time as zip keeps it: local time, to two seconds, from 1980.
fn dos_time(modified: SystemTime) -> (u16, u16) {
    let at: DateTime<Local> = modified.into();
    if at.year() < 1980 {
        return (0, (1 << 5) | 1);
    }
    let time = (at.hour() << 11) | (at.minute() << 5) | (at.second() / 2);
    let date = ((at.year() as u32 - 1980) << 9) | (at.month() << 5) | at.day();
    (time as u16, date as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(captures: &Path, dir: &str, stem: &str, audio: usize) {
        let dir = captures.join(dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(format!("{stem}.wav")), vec![7u8; audio]).unwrap();
        fs::write(dir.join(format!("{stem}.txt")), format!("transcript: {stem}\n")).unwrap();
    }

    fn u16_at(bytes: &[u8], at: usize) -> u16 {
        u16::from_le_bytes([bytes[at], bytes[at + 1]])
    }

    fn u32_at(bytes: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    }

    /// Each entry's name and contents, read the way an unzipper does: from
    /// the central directory the end record points at, through each local
    /// header, checking the checksum.
    fn unzip(bytes: &[u8]) -> Vec<(String, Vec<u8>)> {
        let end = bytes.len() - 22;
        assert_eq!(END_OF_CENTRAL, u32_at(bytes, end));
        let entries = u16_at(bytes, end + 10) as usize;
        let mut at = u32_at(bytes, end + 16) as usize;
        let mut out = Vec::new();
        for _ in 0..entries {
            assert_eq!(CENTRAL_HEADER, u32_at(bytes, at));
            let (crc, size) = (u32_at(bytes, at + 16), u32_at(bytes, at + 20) as usize);
            let name_len = u16_at(bytes, at + 28) as usize;
            let local = u32_at(bytes, at + 42) as usize;
            let name = String::from_utf8(bytes[at + 46..at + 46 + name_len].to_vec()).unwrap();
            assert_eq!(LOCAL_HEADER, u32_at(bytes, local));
            assert_eq!(STORED, u16_at(bytes, local + 8));
            let data_at = local + 30 + u16_at(bytes, local + 26) as usize + u16_at(bytes, local + 28) as usize;
            let data = bytes[data_at..data_at + size].to_vec();
            assert_eq!(crc, crc32fast::hash(&data), "{name}");
            out.push((name, data));
            at += 46 + name_len;
        }
        out
    }

    #[test]
    fn each_kind_counts_its_own_clips_audio() {
        let captures = tempfile::tempdir().unwrap();
        clip(captures.path(), UTTERANCE_DIR, "utt-1", 300);
        clip(captures.path(), UTTERANCE_DIR, "utt-2", 200);
        clip(captures.path(), WAKE_SILENT_DIR, "wake-1", 50);
        clip(captures.path(), WAKE_ACCEPTED_DIR, "wake-2", 70);
        assert_eq!(Held { clips: 2, bytes: 500 }, held(captures.path(), AttachmentKind::Commands));
        assert_eq!(Held { clips: 2, bytes: 120 }, held(captures.path(), AttachmentKind::WakeAudio));
        assert_eq!(Held { clips: 4, bytes: 620 }, held(captures.path(), AttachmentKind::AllAudio));
        assert_eq!(Held::default(), held(captures.path(), AttachmentKind::Log));
        assert_eq!(Held::default(), held(&captures.path().join("nothing-here"), AttachmentKind::AllAudio));
    }

    #[test]
    fn a_bundle_holds_every_clip_and_sidecar_in_order() {
        let captures = tempfile::tempdir().unwrap();
        clip(captures.path(), WAKE_REJECTED_DIR, "wake-2", 40);
        clip(captures.path(), WAKE_SILENT_DIR, "wake-1", 30);
        clip(captures.path(), UTTERANCE_DIR, "utt-1", 20);
        let target = captures.path().join("wake-audio.zip");
        bundle(captures.path(), AttachmentKind::WakeAudio, &target).unwrap();
        let entries = unzip(&fs::read(&target).unwrap());
        let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(vec!["wake-1.txt", "wake-1.wav", "wake-2.txt", "wake-2.wav"], names);
        assert_eq!(vec![7u8; 30], entries[1].1);
        assert_eq!(b"transcript: wake-2\n".to_vec(), entries[2].1);
    }

    #[test]
    fn nothing_recorded_writes_no_bundle() {
        let captures = tempfile::tempdir().unwrap();
        let target = captures.path().join("commands.zip");
        let error = bundle(captures.path(), AttachmentKind::Commands, &target).unwrap_err();
        assert_eq!(io::ErrorKind::NotFound, error.kind());
        assert!(!target.exists());
    }

    #[test]
    fn only_recordings_bundle() {
        let captures = tempfile::tempdir().unwrap();
        let error = bundle(captures.path(), AttachmentKind::Screenshot, &captures.path().join("x.zip")).unwrap_err();
        assert_eq!(io::ErrorKind::InvalidInput, error.kind());
    }

    #[test]
    fn times_go_in_as_zip_keeps_them() {
        let at = Local.with_ymd_and_hms(2026, 12, 24, 13, 45, 31).unwrap();
        assert_eq!(((13 << 11) | (45 << 5) | 15, (46 << 9) | (12 << 5) | 24), dos_time(at.into()));
    }

    use chrono::TimeZone;
}
