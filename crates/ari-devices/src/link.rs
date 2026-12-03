//! A connection to another device, whatever carries it: frames in order each
//! way, a two-byte length and the bytes. TCP carries them itself; a Bluetooth
//! connection is carried by the frontend, which hands over the bytes it
//! receives and sends the bytes it's given.

use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use socket2::{SockRef, TcpKeepalive};

use crate::Error;
use crate::net::Host;

/// A quiet TCP connection is probed after this long, then every
/// [`KEEPALIVE_INTERVAL`], and given up on after [`KEEPALIVE_PROBES`] go
/// unanswered: a device gone from the network is noticed in a minute and a
/// half.
const KEEPALIVE_IDLE: Duration = Duration::from_secs(60);
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(10);
#[cfg(any(target_os = "linux", target_os = "android", target_os = "macos"))]
const KEEPALIVE_PROBES: u32 = 3;

/// The sending half of a link.
pub(crate) trait Wire: Send + Sync {
    fn send(&self, frame: &[u8]) -> Result<(), Error>;
    fn close(&self);
}

/// The receiving half of a link.
pub(crate) trait Incoming: Send {
    /// The next frame, waiting at most `timeout`, or for as long as it takes.
    fn next(&mut self, timeout: Option<Duration>) -> Result<Vec<u8>, Error>;
}

pub(crate) struct Link {
    pub wire: Arc<dyn Wire>,
    pub incoming: Box<dyn Incoming>,
    /// Carried over Bluetooth rather than the network.
    pub bluetooth: bool,
}

impl Link {
    pub fn tcp(stream: TcpStream) -> Result<Self, Error> {
        // A device that drops off the network sends nothing to say so: the
        // probes find it gone, so the session ends and the device is looked
        // for, over Bluetooth too.
        let keepalive = TcpKeepalive::new()
            .with_time(KEEPALIVE_IDLE)
            .with_interval(KEEPALIVE_INTERVAL);
        #[cfg(any(target_os = "linux", target_os = "android", target_os = "macos"))]
        let keepalive = keepalive.with_retries(KEEPALIVE_PROBES);
        SockRef::from(&stream)
            .set_tcp_keepalive(&keepalive)
            .map_err(link)?;
        let reading = stream.try_clone().map_err(link)?;
        Ok(Self {
            wire: Arc::new(TcpWire(stream)),
            incoming: Box::new(TcpIncoming(reading)),
            bluetooth: false,
        })
    }

    /// The Bluetooth connection `id`, whose received bytes arrive on `bytes`
    /// and whose sending goes through `host`.
    pub fn bluetooth(id: u64, host: Arc<dyn Host>, bytes: Receiver<Vec<u8>>) -> Self {
        Self {
            wire: Arc::new(BluetoothWire { id, host }),
            incoming: Box::new(BluetoothIncoming {
                bytes,
                held: Vec::new(),
            }),
            bluetooth: true,
        }
    }
}

struct TcpWire(TcpStream);

impl Wire for TcpWire {
    fn send(&self, frame: &[u8]) -> Result<(), Error> {
        let mut stream = &self.0;
        stream.write_all(&framed(frame)?).map_err(link)?;
        stream.flush().map_err(link)
    }

    fn close(&self) {
        let _ = self.0.shutdown(Shutdown::Both);
    }
}

struct TcpIncoming(TcpStream);

impl Incoming for TcpIncoming {
    fn next(&mut self, timeout: Option<Duration>) -> Result<Vec<u8>, Error> {
        self.0.set_read_timeout(timeout).map_err(link)?;
        let mut length = [0; 2];
        self.0.read_exact(&mut length).map_err(link)?;
        let mut frame = vec![0; u16::from_be_bytes(length).into()];
        self.0.read_exact(&mut frame).map_err(link)?;
        Ok(frame)
    }
}

struct BluetoothWire {
    id: u64,
    host: Arc<dyn Host>,
}

impl Wire for BluetoothWire {
    fn send(&self, frame: &[u8]) -> Result<(), Error> {
        self.host.bluetooth_send(self.id, &framed(frame)?);
        Ok(())
    }

    fn close(&self) {
        self.host.bluetooth_close(self.id);
    }
}

struct BluetoothIncoming {
    bytes: Receiver<Vec<u8>>,
    /// What's arrived of frames not yet whole: the frontend hands bytes over
    /// as the radio delivers them, in pieces of its own size.
    held: Vec<u8>,
}

impl Incoming for BluetoothIncoming {
    fn next(&mut self, timeout: Option<Duration>) -> Result<Vec<u8>, Error> {
        let deadline = timeout.map(|t| Instant::now() + t);
        loop {
            if let Some(frame) = whole_frame(&mut self.held) {
                return Ok(frame);
            }
            let more = match deadline {
                Some(deadline) => self
                    .bytes
                    .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                    .map_err(|error| match error {
                        RecvTimeoutError::Timeout => Error::Link("timed out".into()),
                        RecvTimeoutError::Disconnected => closed(),
                    })?,
                None => self.bytes.recv().map_err(|_| closed())?,
            };
            self.held.extend(more);
        }
    }
}

/// The first whole frame in `held`, taken out of it.
fn whole_frame(held: &mut Vec<u8>) -> Option<Vec<u8>> {
    let length = usize::from(u16::from_be_bytes([*held.first()?, *held.get(1)?]));
    if held.len() < 2 + length {
        return None;
    }
    let frame = held[2..2 + length].to_vec();
    held.drain(..2 + length);
    Some(frame)
}

fn framed(frame: &[u8]) -> Result<Vec<u8>, Error> {
    let length = u16::try_from(frame.len()).map_err(|_| Error::TooLarge)?;
    let mut framed = length.to_be_bytes().to_vec();
    framed.extend_from_slice(frame);
    Ok(framed)
}

fn closed() -> Error {
    Error::Link("the Bluetooth connection closed".into())
}

fn link(error: impl std::fmt::Display) -> Error {
    Error::Link(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_come_out_whole_however_the_bytes_arrived() {
        let mut held = Vec::new();
        let stream = [
            framed(b"hello").unwrap(),
            framed(b"").unwrap(),
            framed(b"ari").unwrap(),
        ]
        .concat();
        let mut frames = Vec::new();
        // The radio's pieces: three bytes at a time.
        for piece in stream.chunks(3) {
            held.extend_from_slice(piece);
            while let Some(frame) = whole_frame(&mut held) {
                frames.push(frame);
            }
        }
        assert_eq!(frames, [b"hello".to_vec(), Vec::new(), b"ari".to_vec()]);
        assert!(held.is_empty());
    }
}
