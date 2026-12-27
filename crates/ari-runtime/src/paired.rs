//! Paired devices for the tests: networks on this computer, with no DNS-SD.

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use ari_devices::sending::{Draft, DraftOutcome};
use ari_devices::{Device, Host, Kind, Member, Network};

struct Quiet;

impl Host for Quiet {
    fn keep(&self, _: &str) {}
    fn changed(&self) {}
    fn log(&self, _: &str) {}
}

/// A phone that sends every message it's asked to, and which they were.
#[derive(Default)]
pub struct Sent(pub Mutex<Vec<Draft>>);

impl Host for Sent {
    fn keep(&self, _: &str) {}
    fn changed(&self) {}
    fn log(&self, _: &str) {}
    fn send_draft(&self, _: &Member, draft: &Draft) -> DraftOutcome {
        self.0.lock().unwrap().push(draft.clone());
        DraftOutcome::Sent
    }
}

pub fn network(name: &str, kind: Kind) -> Arc<Network> {
    network_with(name, kind, Arc::new(Quiet))
}

pub fn network_with(name: &str, kind: Kind, host: Arc<dyn Host>) -> Arc<Network> {
    let device = Device::new(name, kind).unwrap();
    Arc::new(Network::start(device, host, false).unwrap())
}

/// Pair `phone` by the code `laptop` shows, and wait for them to be in touch.
pub fn pair(laptop: &Network, phone: &Network) {
    let mut invite = laptop.invite().unwrap();
    invite.addresses = vec![SocketAddr::new(Ipv4Addr::LOCALHOST.into(), laptop.port())];
    phone.pair(&invite).unwrap();
    let (laptop_id, phone_id) = (laptop.device(Device::id), phone.device(Device::id));
    assert!(eventually(
        || laptop.connected().contains(&phone_id) && phone.connected().contains(&laptop_id)
    ));
}

/// A laptop and a phone, paired and in touch.
pub fn in_touch() -> (Arc<Network>, Arc<Network>) {
    let (laptop, phone) = (
        network("Laptop", Kind::Computer),
        network("Pixel", Kind::Phone),
    );
    pair(&laptop, &phone);
    (laptop, phone)
}

pub fn eventually(done: impl Fn() -> bool) -> bool {
    (0..100).any(|_| {
        done() || {
            thread::sleep(Duration::from_millis(50));
            false
        }
    })
}
