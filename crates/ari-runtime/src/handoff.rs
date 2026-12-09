//! Handing the conversation between paired devices: the engine's
//! [`PairedDevices`] on `ari-devices`' [`Network`], the same for every
//! frontend.

use std::sync::{Arc, Weak};

use ari_devices::handoff::{self, HandoffError};
use ari_devices::{Kind, Member, Network};
use ari_engine::device_handoff::{
    DeviceKind, Exchange, HandoffDevice, HandoffFailure, PairedDevices,
};

use crate::Runtime;

/// Join the paired devices to `runtime`'s engine: "continue this on my
/// phone" hands them the conversation, and one handed to this device is the
/// conversation it follows up on. The network shows it through its host.
/// Each holds the other weakly, so either can end first.
pub fn attach(network: &Arc<Network>, runtime: &Arc<Runtime>) {
    runtime
        .engine()
        .set_paired_devices(Some(Arc::new(PairedHandoff {
            network: Arc::downgrade(network),
        })));
    let runtime = Arc::downgrade(runtime);
    network.on_handoff(move |exchanges| {
        if let Some(runtime) = runtime.upgrade() {
            let exchanges: Vec<Exchange> = exchanges
                .iter()
                .map(|e| Exchange {
                    user: e.user.clone(),
                    answer: e.answer.clone(),
                    markdown: e.markdown.clone(),
                })
                .collect();
            runtime.engine().adopt_conversation(&exchanges);
        }
    });
}

struct PairedHandoff {
    network: Weak<Network>,
}

fn device(id: String, name: String, kind: Kind) -> HandoffDevice {
    let kind = match kind {
        Kind::Phone => DeviceKind::Phone,
        Kind::Computer => DeviceKind::Computer,
    };
    HandoffDevice { id, name, kind }
}

impl PairedDevices for PairedHandoff {
    fn this_device(&self) -> HandoffDevice {
        let Some(network) = self.network.upgrade() else {
            return device(String::new(), String::new(), Kind::Computer);
        };
        network.device(|d| device(d.id().to_string(), d.name().to_string(), d.kind()))
    }

    fn paired(&self) -> Vec<HandoffDevice> {
        let Some(network) = self.network.upgrade() else {
            return Vec::new();
        };
        network.device(|d| {
            d.paired()
                .into_iter()
                .map(|m: &Member| device(m.id().to_string(), m.name.clone(), m.kind))
                .collect()
        })
    }

    fn hand_off(&self, id: &str, exchanges: &[Exchange]) -> Result<(), HandoffFailure> {
        let network = self.network.upgrade().ok_or(HandoffFailure::NotInTouch)?;
        let to = network
            .device(|d| {
                d.paired()
                    .into_iter()
                    .map(Member::id)
                    .find(|member| member.to_string() == id)
            })
            .ok_or(HandoffFailure::NotInTouch)?;
        let exchanges: Vec<handoff::Exchange> = exchanges
            .iter()
            .map(|e| handoff::Exchange {
                user: e.user.clone(),
                answer: e.answer.clone(),
                markdown: e.markdown.clone(),
            })
            .collect();
        network
            .hand_off(to, &exchanges)
            .map_err(|error| match error {
                HandoffError::NotInTouch => HandoffFailure::NotInTouch,
                HandoffError::NoAnswer => HandoffFailure::NoAnswer,
                HandoffError::TooLarge => HandoffFailure::TooLarge,
            })
    }
}

#[cfg(test)]
mod tests {
    use std::net::{Ipv4Addr, SocketAddr};
    use std::thread;
    use std::time::Duration;

    use ari_devices::{Device, Host};
    use ari_engine::ConversationMemory;

    use super::*;
    use crate::{Providers, Reply};

    struct Quiet;

    impl Host for Quiet {
        fn keep(&self, _: &str) {}
        fn changed(&self) {}
        fn log(&self, _: &str) {}
    }

    fn network(name: &str, kind: Kind) -> Arc<Network> {
        let device = Device::new(name, kind).unwrap();
        Arc::new(Network::start(device, Arc::new(Quiet), false).unwrap())
    }

    fn eventually(done: impl Fn() -> bool) -> bool {
        (0..100).any(|_| {
            done() || {
                thread::sleep(Duration::from_millis(50));
                false
            }
        })
    }

    #[test]
    fn a_conversation_handed_off_is_followed_up_on_by_the_device_it_went_to() {
        let (laptop, phone) = (
            network("Laptop", Kind::Computer),
            network("Pixel", Kind::Phone),
        );
        let mut invite = laptop.invite().unwrap();
        invite.addresses = vec![SocketAddr::new(Ipv4Addr::LOCALHOST.into(), laptop.port())];
        phone.pair(&invite).unwrap();
        assert!(eventually(
            || laptop.connected().len() == 1 && phone.connected().len() == 1
        ));
        let (on_laptop, on_phone) = (
            Arc::new(Runtime::new(Providers::default())),
            Arc::new(Runtime::new(Providers::default())),
        );
        attach(&laptop, &on_laptop);
        attach(&phone, &on_phone);

        on_laptop.engine().adopt_conversation(&[Exchange {
            user: "suggest a book about the sea".into(),
            answer: "Moby-Dick.".into(),
            markdown: None,
        }]);
        assert_eq!(
            on_phone.engine().conversation_memory(),
            ConversationMemory::None
        );
        let (reply, _) = on_laptop.reply("continue this on my phone", None, true, None);
        assert!(
            matches!(reply, Reply::Text { ref body, .. } if body == "Done, it's on Pixel."),
            "{reply:?}"
        );
        assert!(matches!(
            on_phone.engine().conversation_memory(),
            ConversationMemory::Live(_)
        ));
    }
}
