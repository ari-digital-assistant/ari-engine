//! Paired devices for Android: this phone's identity, pairing with a
//! computer's QR code or short code, and the local-network link to the
//! others (`ari_devices`).

use std::sync::Arc;

use ari_devices::handoff::Exchange;
use ari_devices::{Device, Error, Host, Invite, Kind, Member, Network};

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiDeviceKind {
    Phone,
    Computer,
}

impl From<Kind> for FfiDeviceKind {
    fn from(kind: Kind) -> Self {
        match kind {
            Kind::Phone => Self::Phone,
            Kind::Computer => Self::Computer,
        }
    }
}

impl From<FfiDeviceKind> for Kind {
    fn from(kind: FfiDeviceKind) -> Self {
        match kind {
            FfiDeviceKind::Phone => Self::Phone,
            FfiDeviceKind::Computer => Self::Computer,
        }
    }
}

/// Another device in the group.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiPairedDevice {
    pub id: String,
    pub name: String,
    pub kind: FfiDeviceKind,
}

impl From<&Member> for FfiPairedDevice {
    fn from(member: &Member) -> Self {
        Self {
            id: member.id().to_string(),
            name: member.name.clone(),
            kind: member.kind.into(),
        }
    }
}

/// One exchange of a conversation handed to this phone: what the user said,
/// and Ari's answer, with its markdown when it had formatting.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiExchange {
    pub user: String,
    pub answer: String,
    pub markdown: Option<String>,
}

/// Why pairing or removing didn't happen, for the user to be told.
#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum FfiDevicesError {
    #[error("not an Ari pairing code")]
    NotAnInvite,
    #[error("the code has expired or been used")]
    InviteGone,
    #[error("not an 8-digit code")]
    NotACode,
    #[error("the device with the code is already paired with others")]
    OtherAlreadyPaired,
    #[error("{reason}")]
    Failed { reason: String },
}

impl From<Error> for FfiDevicesError {
    fn from(error: Error) -> Self {
        match error {
            Error::NotAnInvite => Self::NotAnInvite,
            Error::InviteGone | Error::CodeGone => Self::InviteGone,
            Error::NotACode => Self::NotACode,
            Error::OtherAlreadyPaired => Self::OtherAlreadyPaired,
            other => Self::Failed {
                reason: other.to_string(),
            },
        }
    }
}

/// What the link tells the app, from its own threads. Hand the work on
/// rather than calling back into [`FfiDevices`] from here.
#[uniffi::export(with_foreign)]
pub trait FfiDevicesHost: Send + Sync {
    /// This device changed: keep `state` with the other secrets. It holds
    /// the private key.
    fn keep(&self, state: String);
    /// The paired devices changed: who they are, or their names.
    fn changed(&self);
    fn log(&self, message: String);
    /// Whether the link needs multicast now: hold a Wi-Fi multicast lock
    /// while it does, and only then, as receiving multicast costs battery.
    fn discovering(&self, on: bool);
    /// Advertise `data` in Ari's Bluetooth service data, in place of what
    /// was, or stop advertising.
    fn bluetooth_advertise(&self, data: Option<Vec<u8>>);
    /// Whether to scan for Ari's Bluetooth advertisements, telling
    /// [`FfiDevices::bluetooth_heard`] each one heard.
    fn bluetooth_scan(&self, on: bool);
    /// Connect to `device`, as it was heard, then tell
    /// [`FfiDevices::bluetooth_opened`], or [`FfiDevices::bluetooth_failed`].
    fn bluetooth_connect(&self, device: String);
    /// Send `bytes` on Bluetooth connection `link`, in order after the last,
    /// split to the connection's MTU.
    fn bluetooth_send(&self, link: u64, bytes: Vec<u8>);
    fn bluetooth_close(&self, link: u64);
    /// Device `from` handed this phone the conversation `exchanges`, oldest
    /// first: add them to the chat and open it, or tell the user. The
    /// engine already follows up on them. `from` hears it arrived once this
    /// returns.
    fn handed_off(&self, from: FfiPairedDevice, exchanges: Vec<FfiExchange>);
}

struct ForeignDevicesHost(Arc<dyn FfiDevicesHost>);

impl Host for ForeignDevicesHost {
    fn keep(&self, state: &str) {
        self.0.keep(state.to_string());
    }

    fn changed(&self) {
        self.0.changed();
    }

    fn log(&self, message: &str) {
        self.0.log(message.to_string());
    }

    fn discovering(&self, on: bool) {
        self.0.discovering(on);
    }

    fn bluetooth_advertise(&self, data: Option<Vec<u8>>) {
        self.0.bluetooth_advertise(data);
    }

    fn bluetooth_scan(&self, on: bool) {
        self.0.bluetooth_scan(on);
    }

    fn bluetooth_connect(&self, device: &str) {
        self.0.bluetooth_connect(device.to_string());
    }

    fn bluetooth_send(&self, link: u64, bytes: &[u8]) {
        self.0.bluetooth_send(link, bytes.to_vec());
    }

    fn bluetooth_close(&self, link: u64) {
        self.0.bluetooth_close(link);
    }

    fn handed_off(&self, from: &Member, exchanges: &[Exchange]) {
        let exchanges = exchanges
            .iter()
            .map(|e| FfiExchange {
                user: e.user.clone(),
                answer: e.answer.clone(),
                markdown: e.markdown.clone(),
            })
            .collect();
        self.0.handed_off(from.into(), exchanges);
    }
}

/// This device among the user's paired devices, linked to the others on
/// the local network for as long as it's held. The calls that pair or
/// remove block on the network: make them off the main thread.
#[derive(uniffi::Object)]
pub struct FfiDevices {
    /// Shared with the voice pipeline's wake vote
    /// ([`FfiVoicePipeline::attach_vote`](crate::voice_pipeline::FfiVoicePipeline::attach_vote)).
    pub(crate) network: Arc<Network>,
}

#[uniffi::export]
impl FfiDevices {
    /// Start with the state `kept` last gave, or, with none, a new identity
    /// named `name`, kept at once so it stays the same device.
    #[uniffi::constructor]
    pub fn start(
        kept: Option<String>,
        name: String,
        kind: FfiDeviceKind,
        host: Arc<dyn FfiDevicesHost>,
    ) -> Result<Arc<Self>, FfiDevicesError> {
        let device = match kept {
            Some(state) => Device::restore(&state)?,
            None => {
                let device = Device::new(&name, kind.into())?;
                host.keep(device.keep());
                device
            }
        };
        let network = Network::start(device, Arc::new(ForeignDevicesHost(host)), true)?;
        Ok(Arc::new(Self {
            network: Arc::new(network),
        }))
    }

    pub fn name(&self) -> String {
        self.network.device(|d| d.name().to_string())
    }

    /// The other devices in the group.
    pub fn paired(&self) -> Vec<FfiPairedDevice> {
        self.network
            .device(|d| d.paired().into_iter().map(FfiPairedDevice::from).collect())
    }

    pub fn rename(&self, name: String) {
        self.network.rename(&name);
    }

    /// Pair with the device whose QR code reads `scanned`.
    pub fn pair(&self, scanned: String) -> Result<FfiPairedDevice, FfiDevicesError> {
        let invite = Invite::parse(&scanned)?;
        Ok((&self.network.pair(&invite)?).into())
    }

    /// Pair with the computer on the network showing the short code `typed`.
    pub fn pair_by_code(&self, typed: String) -> Result<FfiPairedDevice, FfiDevicesError> {
        Ok((&self.network.pair_by_code(&typed)?).into())
    }

    /// Ari's service data, `data`, heard from Bluetooth device `device`.
    pub fn bluetooth_heard(&self, device: String, data: Vec<u8>) {
        self.network.bluetooth_heard(&device, &data);
    }

    /// Bluetooth connection `link` opened with `device`: one asked for
    /// (`outgoing`), or one another device made to this one.
    pub fn bluetooth_opened(&self, link: u64, device: String, outgoing: bool) {
        self.network.bluetooth_opened(link, &device, outgoing);
    }

    /// `bytes` arrived on Bluetooth connection `link`, in order.
    pub fn bluetooth_received(&self, link: u64, bytes: Vec<u8>) {
        self.network.bluetooth_received(link, &bytes);
    }

    pub fn bluetooth_closed(&self, link: u64) {
        self.network.bluetooth_closed(link);
    }

    /// The connection asked for to `device` won't open.
    pub fn bluetooth_failed(&self, device: String) {
        self.network.bluetooth_failed(&device);
    }

    /// Remove the paired device with id `id`, telling the others and it.
    pub fn remove(&self, id: String) -> Result<(), FfiDevicesError> {
        let member = self
            .network
            .device(|d| {
                d.paired()
                    .into_iter()
                    .find(|m| m.id().to_string() == id)
                    .map(Member::id)
            })
            .ok_or_else(|| FfiDevicesError::Failed {
                reason: format!("{id} isn't paired"),
            })?;
        Ok(self.network.remove(member)?)
    }
}

#[cfg(test)]
mod tests {
    use std::net::{Ipv4Addr, SocketAddr};
    use std::sync::Mutex;

    use super::*;

    #[derive(Default)]
    struct Kept(Mutex<Vec<String>>);

    impl FfiDevicesHost for Kept {
        fn keep(&self, state: String) {
            self.0.lock().unwrap().push(state);
        }

        fn changed(&self) {}

        fn log(&self, _: String) {}

        fn discovering(&self, _: bool) {}

        fn bluetooth_advertise(&self, _: Option<Vec<u8>>) {}

        fn bluetooth_scan(&self, _: bool) {}

        fn bluetooth_connect(&self, _: String) {}

        fn bluetooth_send(&self, _: u64, _: Vec<u8>) {}

        fn bluetooth_close(&self, _: u64) {}
        fn handed_off(&self, _: FfiPairedDevice, _: Vec<FfiExchange>) {}
    }

    impl Host for Kept {
        fn keep(&self, _: &str) {}

        fn changed(&self) {}

        fn log(&self, _: &str) {}
    }

    fn phone() -> (Arc<FfiDevices>, Arc<Kept>) {
        let host = Arc::new(Kept::default());
        let phone =
            FfiDevices::start(None, "Pixel".into(), FfiDeviceKind::Phone, host.clone()).unwrap();
        (phone, host)
    }

    #[test]
    fn a_new_phone_keeps_its_identity_at_once_and_comes_back_the_same() {
        let (phone, host) = phone();
        let kept = host.0.lock().unwrap()[0].clone();
        let again = FfiDevices::start(
            Some(kept),
            "Ignored".into(),
            FfiDeviceKind::Phone,
            host.clone(),
        )
        .unwrap();
        assert_eq!(phone.name(), "Pixel");
        assert_eq!(again.name(), "Pixel");
    }

    #[test]
    fn a_phone_pairs_by_scanning_a_computer_s_code() {
        let laptop = Network::start(
            Device::new("Laptop", Kind::Computer).unwrap(),
            Arc::new(Kept::default()),
            false,
        )
        .unwrap();
        let mut invite = laptop.invite().unwrap();
        invite.addresses = vec![SocketAddr::new(Ipv4Addr::LOCALHOST.into(), laptop.port())];
        let (phone, host) = phone();

        let paired = phone.pair(invite.encode()).unwrap();
        assert_eq!(paired.name, "Laptop");
        assert_eq!(paired.kind, FfiDeviceKind::Computer);
        assert_eq!(phone.paired(), [paired]);
        assert!(
            host.0.lock().unwrap().len() >= 2,
            "kept when made, and when paired"
        );
    }

    #[test]
    fn what_isn_t_a_pairing_code_is_said_so() {
        let (phone, _) = phone();
        assert!(matches!(
            phone.pair("https://heyari.dev".into()),
            Err(FfiDevicesError::NotAnInvite)
        ));
        assert!(matches!(
            phone.pair_by_code("1234".into()),
            Err(FfiDevicesError::NotACode)
        ));
    }
}
