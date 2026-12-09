//! The links to the other devices. On the local network a TCP listener lets
//! them reach this one and DNS-SD lets members find each other; over
//! Bluetooth the frontend runs the radio on the engine's behalf. Either way
//! the same sessions run on top.
//!
//! Each member announces itself as `_ari._tcp`, named by its beacon, which
//! only the group can read; a device showing a short code also announces
//! `_ari-pair._tcp` while the code lasts. Over Bluetooth every device
//! advertises a kind byte and eight more in Ari's service data: its beacon as
//! a member, the beacon of the QR code it's showing, or that it's showing a
//! short code. When a session opens, each side sends every record it holds,
//! so whatever one missed while they were apart reaches it then.
//!
//! Everything blocks: [`Network`] runs its own threads, and a frontend calls
//! [`Network::pair`] and [`Network::pair_by_code`] off its main loop.
//!
//! On a phone, listening costs battery: Wi-Fi only passes multicast to an app
//! holding a lock, and a Bluetooth scan keeps the radio busy. So members are
//! looked for in short bursts, further apart the longer one stays away, and
//! only while one is out of touch. A device listens on the port it used last,
//! so the others can reach it where they knew it was without looking at all.

use std::collections::{HashMap, HashSet};
use std::io;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use mdns_sd::{ServiceDaemon, ServiceEvent, ServiceInfo};

use crate::bytes::{self, from_hex, hex};
use crate::device::INVITE_MS;
use crate::handoff::{Exchange, HandoffError};
use crate::link::{Incoming, Link, Wire};
use crate::vote::{Ballot, Claim, Claims};
use crate::{Answer, Device, DeviceId, Error, Invite, Member, Message, Outgoing, Paired, Session};

const SERVICE: &str = "_ari._tcp.local.";
const PAIRING: &str = "_ari-pair._tcp.local.";

const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
/// How long a handshake waits for the other device's frame.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
/// How long typing a code looks for devices showing one on the network.
const LOOK_FOR_CODES: Duration = Duration::from_secs(3);
/// How long it looks over Bluetooth, when the network had none.
const LISTEN_FOR_CODES: Duration = Duration::from_secs(6);
/// How long pairing by a QR code looks over Bluetooth for the device showing
/// it, when its addresses on the network don't answer.
const LISTEN_FOR_PAIRING: Duration = Duration::from_secs(10);
/// How long a Bluetooth connection the frontend was asked for may take.
const BLUETOOTH_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
/// How long the member with the later id waits before moving a Bluetooth
/// session to the network, the other having gone first.
const MOVE_WAIT: Duration = Duration::from_secs(5);
/// How often the link looks at what it should be doing: renewing what it
/// announces as the beacon changes, ending a code on show, looking for and
/// reaching members out of touch.
const TICK: Duration = Duration::from_secs(30);
/// How long one burst of looking for members lasts: until the next tick.
const BURST: Duration = Duration::from_secs(20);
/// The waits between bursts, and between tries at reaching a member out of
/// touch, start here and double up to the longest.
const FIRST_WAIT: Duration = Duration::from_secs(30);
const LONGEST_WAIT: Duration = Duration::from_secs(300);
/// How long a handoff waits for the member to say it has it: a long
/// conversation takes a few seconds over Bluetooth.
const HANDOFF_WAIT: Duration = Duration::from_secs(10);
/// How often DNS-SD checks this device's addresses: they rarely change, and
/// its default of every 5 seconds wakes a phone for nothing.
const ADDRESS_CHECK_SECS: u32 = 60;

/// What a Bluetooth advertisement says, in its first byte.
const ADVERT_MEMBER: u8 = 1;
const ADVERT_PAIRING: u8 = 2;
const ADVERT_CODE: u8 = 3;

/// What the link tells the frontend.
pub trait Host: Send + Sync {
    /// The device changed: keep `state` with the other secrets.
    fn keep(&self, state: &str);
    /// The paired devices changed: who they are, or their names.
    fn changed(&self);
    fn log(&self, message: &str);
    /// Whether the link needs multicast now: it's looking for members, or
    /// for a device showing a short code. A phone holds a multicast lock
    /// while it does.
    fn discovering(&self, _on: bool) {}
    /// Advertise `data` in Ari's Bluetooth service data, in place of what
    /// was, or stop advertising.
    fn bluetooth_advertise(&self, _data: Option<Vec<u8>>) {}
    /// Whether to scan for Ari's Bluetooth advertisements, each one heard
    /// told to [`Network::bluetooth_heard`].
    fn bluetooth_scan(&self, _on: bool) {}
    /// Connect to `device`, as it was heard, then tell
    /// [`Network::bluetooth_opened`], or [`Network::bluetooth_failed`].
    fn bluetooth_connect(&self, _device: &str) {}
    /// Send `bytes` on Bluetooth connection `link`, in order after the last.
    fn bluetooth_send(&self, _link: u64, _bytes: &[u8]) {}
    fn bluetooth_close(&self, _link: u64) {}
    /// Member `from` handed this device the conversation `exchanges`, oldest
    /// first: show it. The member hears it arrived once this returns.
    fn handed_off(&self, _from: &Member, _exchanges: &[Exchange]) {}
}

/// The links to the other devices, running until it's dropped.
pub struct Network {
    inner: Arc<Inner>,
}

struct Inner {
    device: Mutex<Device>,
    host: Arc<dyn Host>,
    port: u16,
    /// Members with a session open, and the session to send on.
    peers: Mutex<HashMap<DeviceId, Arc<Peer>>>,
    /// Where each member was last found on the network.
    found: Mutex<HashMap<DeviceId, SocketAddr>>,
    /// Messages for members out of touch, sent when a session opens.
    waiting: Mutex<HashMap<DeviceId, Vec<Message>>>,
    /// Members a session is being opened with: one may be found twice in a
    /// moment, and one attempt at a time is enough.
    reaching: Mutex<HashSet<DeviceId>>,
    /// When each member that couldn't be reached is tried again.
    retries: Mutex<HashMap<DeviceId, Retry>>,
    /// The bursts of looking for members.
    looking: Mutex<Looking>,
    /// This device's addresses on the network, as last told to members on
    /// Bluetooth sessions.
    addresses: Mutex<Vec<SocketAddr>>,
    /// The members' claims to wakes, for this device's wake votes.
    claims: Arc<Mutex<Claims>>,
    /// Whether this device's voice session is in a conversation with the
    /// user, and the members that said theirs is.
    conversation: AtomicBool,
    talking: Mutex<HashSet<DeviceId>>,
    /// Handoffs sent and not yet answered, by id: the member each went to,
    /// and the caller waiting.
    handoffs: Mutex<HashMap<u64, (DeviceId, Sender<()>)>>,
    next_handoff: AtomicU64,
    /// Where a conversation handed to this device goes before the host shows
    /// it: the engine, to follow up on.
    adopt: Mutex<Option<Adopt>>,
    /// The reasons multicast is needed now; the host hears when there come
    /// to be some, and when there are none left.
    listening: Mutex<u32>,
    mdns: Option<Mdns>,
    bluetooth: Bluetooth,
    stopped: AtomicBool,
    listener: Mutex<Option<JoinHandle<()>>>,
}

type Adopt = Arc<dyn Fn(&[Exchange]) + Send + Sync>;

struct Peer {
    link: Arc<dyn Wire>,
    session: Mutex<Session>,
    bluetooth: bool,
}

struct Retry {
    next: Instant,
    wait: Duration,
}

struct Looking {
    /// When the burst under way ends, and whether it browses DNS-SD.
    until: Option<Instant>,
    browsing: bool,
    next: Instant,
    wait: Duration,
}

struct Mdns {
    daemon: ServiceDaemon,
    /// The full names announced now: this device as a member, and its
    /// short code while one is on show.
    member: Mutex<Option<String>>,
    pairing: Mutex<Option<(String, i64)>>,
}

#[derive(Default)]
struct Bluetooth {
    /// The bytes arriving on each open connection, for its link.
    links: Mutex<HashMap<u64, Sender<Vec<u8>>>>,
    /// The Bluetooth device each member was last heard as.
    heard: Mutex<HashMap<DeviceId, String>>,
    /// Connections asked of the frontend, by device, and who's waiting.
    asked: Mutex<HashMap<String, Sender<Result<Link, Error>>>>,
    /// Searches under way for devices advertising a kind (and a beacon).
    searches: Mutex<HashMap<u64, Search>>,
    next_search: AtomicU64,
    /// The reasons to scan now, as for [`Inner::listening`].
    scanning: Mutex<u32>,
    /// What's advertised now.
    advertised: Mutex<Option<Vec<u8>>>,
    /// A code on show: what's advertised for it, until when.
    showing: Mutex<Option<(Vec<u8>, i64)>>,
}

struct Search {
    kind: u8,
    beacon: Option<[u8; 8]>,
    heard: Sender<String>,
}

/// Where pairing reached the other device.
enum Place {
    Network(SocketAddr),
    Bluetooth(String),
}

impl Network {
    /// Start listening for other devices, and, with `discover`, announcing
    /// this one and looking for members with DNS-SD. Bluetooth runs as the
    /// host does.
    pub fn start(mut device: Device, host: Arc<dyn Host>, discover: bool) -> Result<Self, Error> {
        // Where it listened last, unless something else has taken the port.
        let listener = device
            .port()
            .and_then(|port| TcpListener::bind((Ipv4Addr::UNSPECIFIED, port)).ok())
            .map_or_else(|| TcpListener::bind((Ipv4Addr::UNSPECIFIED, 0)), Ok)
            .map_err(link)?;
        let port = listener.local_addr().map_err(link)?.port();
        if device.port() != Some(port) {
            device.set_port(port);
            host.keep(&device.keep());
        }
        let mdns = if discover {
            let daemon = ServiceDaemon::new().map_err(link)?;
            daemon
                .set_ip_check_interval(ADDRESS_CHECK_SECS)
                .map_err(link)?;
            Some(Mdns {
                daemon,
                member: Mutex::default(),
                pairing: Mutex::default(),
            })
        } else {
            None
        };
        let inner = Arc::new(Inner {
            device: Mutex::new(device),
            host,
            port,
            peers: Mutex::default(),
            found: Mutex::default(),
            waiting: Mutex::default(),
            reaching: Mutex::default(),
            retries: Mutex::default(),
            looking: Mutex::new(Looking {
                until: None,
                browsing: false,
                next: Instant::now(),
                wait: FIRST_WAIT,
            }),
            addresses: Mutex::new(local_addresses(port)),
            claims: Arc::default(),
            conversation: AtomicBool::new(false),
            talking: Mutex::default(),
            handoffs: Mutex::default(),
            next_handoff: AtomicU64::new(0),
            adopt: Mutex::default(),
            listening: Mutex::new(0),
            mdns,
            bluetooth: Bluetooth::default(),
            stopped: AtomicBool::new(false),
            listener: Mutex::default(),
        });
        let weak = Arc::downgrade(&inner);
        let listening = thread::Builder::new()
            .name("AriDevicesListen".into())
            .spawn(move || listen(weak, listener))
            .map_err(link)?;
        *inner.listener.lock().expect("listener") = Some(listening);
        inner.announce();
        spawn("AriDevicesTick", Arc::downgrade(&inner), tick);
        Ok(Self { inner })
    }

    /// Read the device: its name, its id, the devices paired with it.
    pub fn device<T>(&self, read: impl FnOnce(&Device) -> T) -> T {
        read(&self.inner.device())
    }

    /// The port this device listens on.
    pub fn port(&self) -> u16 {
        self.inner.port
    }

    /// The members a session is open with now.
    pub fn connected(&self) -> Vec<DeviceId> {
        self.inner
            .peers
            .lock()
            .expect("peers")
            .keys()
            .copied()
            .collect()
    }

    /// A QR code to show, listing this device's addresses on the network,
    /// and advertised over Bluetooth while it lasts.
    pub fn invite(&self) -> Result<Invite, Error> {
        let addresses = local_addresses(self.inner.port);
        let invite = self.inner.device().invite(addresses, now())?;
        self.inner
            .show(advert(ADVERT_PAIRING, invite.beacon()), now() + INVITE_MS);
        Ok(invite)
    }

    /// A short code to show, announced on the network and over Bluetooth
    /// while it lasts.
    pub fn offer_code(&self) -> Result<String, Error> {
        let code = self.inner.device().offer_code(now())?;
        if let Some(mdns) = &self.inner.mdns {
            let name = hex(&bytes::random::<8>()?);
            let info = ServiceInfo::new(
                PAIRING,
                &name,
                &format!("ari-{name}.local."),
                (),
                self.inner.port,
                HashMap::<String, String>::new(),
            )
            .map_err(link)?
            .enable_addr_auto();
            let full = info.get_fullname().to_string();
            mdns.daemon.register(info).map_err(link)?;
            if let Some((old, _)) = mdns
                .pairing
                .lock()
                .expect("pairing")
                .replace((full, now() + INVITE_MS))
            {
                let _ = mdns.daemon.unregister(&old);
            }
        }
        self.inner
            .show(advert(ADVERT_CODE, bytes::random()?), now() + INVITE_MS);
        Ok(code)
    }

    /// Pair with the device whose QR code was scanned: at one of the
    /// addresses it lists, or, when none answers, over Bluetooth. The device
    /// it paired with.
    pub fn pair(&self, invite: &Invite) -> Result<Member, Error> {
        let (mut link, place) = match reach_any(&invite.addresses) {
            Ok((stream, address)) => (Link::tcp(stream)?, Place::Network(address)),
            Err(error) => {
                let device = self
                    .inner
                    .bluetooth_search(
                        ADVERT_PAIRING,
                        Some(invite.beacon()),
                        Instant::now() + LISTEN_FOR_PAIRING,
                        &[],
                    )
                    .ok_or(error)?;
                (
                    self.inner.bluetooth_link(&device)?,
                    Place::Bluetooth(device),
                )
            }
        };
        let (scanning, first) = self.inner.device().scan(invite)?;
        link.wire.send(&first)?;
        let reply = link.incoming.next(Some(HANDSHAKE_TIMEOUT));
        link.wire.close();
        let paired = self.inner.device().finish_scan(scanning, &reply?)?;
        Ok(self.inner.paired_at(paired, place))
    }

    /// Pair by the short code typed, with whichever device showing one it's
    /// for: on the network, or over Bluetooth when the network has none.
    pub fn pair_by_code(&self, typed: &str) -> Result<Member, Error> {
        // Before looking: a mistyped code is said so at once.
        crate::shortcode::digits(typed)?;
        let on_network = self.code_offers_on_network()?;
        let mut last = Error::Link("no device nearby is showing a code".into());
        if !on_network.is_empty() {
            match self.pair_by_code_at(typed, &on_network) {
                Ok(member) => return Ok(member),
                Err(error) => last = error,
            }
        }
        // Each device showing a code is tried as it's heard.
        let until = Instant::now() + LISTEN_FOR_CODES;
        let mut tried = Vec::new();
        while let Some(device) = self
            .inner
            .bluetooth_search(ADVERT_CODE, None, until, &tried)
        {
            tried.push(device.clone());
            let paired = self.inner.bluetooth_link(&device).and_then(|link| {
                self.pair_by_code_on(typed, link, Place::Bluetooth(device.clone()))
            });
            match paired {
                Ok(member) => return Ok(member),
                Err(error) => last = error,
            }
        }
        Err(last)
    }

    /// The addresses of devices on the network showing a short code, but
    /// this one.
    fn code_offers_on_network(&self) -> Result<Vec<SocketAddr>, Error> {
        let Some(mdns) = &self.inner.mdns else {
            return Ok(Vec::new());
        };
        self.inner.listen(true);
        let offers = mdns.daemon.browse(PAIRING);
        let deadline = Instant::now() + LOOK_FOR_CODES;
        let own = mdns
            .pairing
            .lock()
            .expect("pairing")
            .as_ref()
            .map(|(full, _)| full.clone());
        let mut addresses = Vec::new();
        let offers = offers
            .inspect_err(|_| self.inner.listen(false))
            .map_err(link)?;
        while let Ok(event) = offers.recv_deadline(deadline) {
            if let ServiceEvent::ServiceResolved(service) = event
                && Some(&service.fullname) != own.as_ref()
            {
                addresses.extend(
                    service
                        .get_addresses_v4()
                        .into_iter()
                        .map(|ip| SocketAddr::new(IpAddr::V4(ip), service.port)),
                );
            }
        }
        let _ = mdns.daemon.stop_browse(PAIRING);
        self.inner.listen(false);
        Ok(addresses)
    }

    pub(crate) fn pair_by_code_at(
        &self,
        typed: &str,
        addresses: &[SocketAddr],
    ) -> Result<Member, Error> {
        let mut last = Error::Link("no device on the network is showing a code".into());
        for address in addresses {
            let paired = reach(*address)
                .and_then(Link::tcp)
                .and_then(|link| self.pair_by_code_on(typed, link, Place::Network(*address)));
            match paired {
                Ok(member) => return Ok(member),
                Err(error) => last = error,
            }
        }
        Err(last)
    }

    fn pair_by_code_on(&self, typed: &str, mut link: Link, place: Place) -> Result<Member, Error> {
        let paired = (|| {
            let (typing, first) = self.inner.device().type_code(typed)?;
            link.wire.send(&first)?;
            let reply = link.incoming.next(Some(HANDSHAKE_TIMEOUT))?;
            let (scanning, first) = self.inner.device().finish_typing(typing, &reply)?;
            link.wire.send(&first)?;
            let reply = link.incoming.next(Some(HANDSHAKE_TIMEOUT))?;
            self.inner.device().finish_scan(scanning, &reply)
        })();
        link.wire.close();
        Ok(self.inner.paired_at(paired?, place))
    }

    /// Rename this device, telling the members.
    pub fn rename(&self, name: &str) {
        let outgoing = self.inner.device().rename(name, now());
        self.inner.kept();
        self.inner.send(outgoing);
    }

    /// Remove member `id` from the group, telling the others and it.
    pub fn remove(&self, id: DeviceId) -> Result<(), Error> {
        let outgoing = self.inner.device().remove(id, now())?;
        self.inner.kept();
        // Over its session while it's open. Nothing more goes to it after,
        // but the connection is left for it to close once it has read its
        // removal: closing it here could reset it with the removal unread.
        self.inner.send(outgoing);
        self.inner.peers.lock().expect("peers").remove(&id);
        Ok(())
    }

    /// The wake word fired here: send `claim` to the members in touch, and
    /// the vote it opens. None when no member is in touch: there's no vote,
    /// and this device answers. While a member is in a conversation with the
    /// user, it wins the vote before it starts, and no claim is sent.
    pub fn claim_wake(&self, claim: Claim) -> Option<Ballot> {
        let woke = Instant::now();
        let peers: Vec<(DeviceId, Arc<Peer>)> = self
            .inner
            .peers
            .lock()
            .expect("peers")
            .iter()
            .map(|(id, peer)| (*id, peer.clone()))
            .collect();
        if peers.is_empty() {
            return None;
        }
        let busy = {
            let talking = self.inner.talking.lock().expect("talking");
            peers
                .iter()
                .map(|(id, _)| *id)
                .filter(|id| talking.contains(id))
                .min()
        };
        if busy.is_none() {
            for (id, peer) in &peers {
                if let Err(error) = peer.send(&Message::Wake(claim)) {
                    self.inner
                        .host
                        .log(&format!("couldn't send {id} a wake claim: {error}"));
                }
            }
        }
        let me = self.inner.device().id();
        Some(Ballot::new(
            self.inner.claims.clone(),
            me,
            claim,
            woke,
            busy,
        ))
    }

    /// Whether this device's voice session is in a conversation with the
    /// user, told to the members in touch now and to each one as its session
    /// opens.
    pub fn set_conversation(&self, active: bool) {
        if self.inner.conversation.swap(active, Ordering::Relaxed) == active {
            return;
        }
        let peers: Vec<Arc<Peer>> = self
            .inner
            .peers
            .lock()
            .expect("peers")
            .values()
            .cloned()
            .collect();
        for peer in peers {
            let _ = peer.send(&Message::Conversation { active });
        }
    }

    /// Hand the conversation `exchanges`, oldest first, to member `to`, and
    /// wait up to [`HANDOFF_WAIT`] for it to say it has it. The oldest are
    /// left out until the rest fit one message.
    pub fn hand_off(&self, to: DeviceId, exchanges: &[Exchange]) -> Result<(), HandoffError> {
        self.inner.hand_off(to, exchanges, HANDOFF_WAIT)
    }

    /// Give a conversation another member hands this device to `adopt`
    /// before the host shows it.
    pub fn on_handoff(&self, adopt: impl Fn(&[Exchange]) + Send + Sync + 'static) {
        *self.inner.adopt.lock().expect("adopt") = Some(Arc::new(adopt));
    }

    /// Member `id` was found at `address`: open a session unless one's open.
    /// DNS-SD calls this as it finds members.
    pub fn found(&self, id: DeviceId, address: SocketAddr) {
        self.inner.found(id, address);
    }

    /// Ari's service data, `data`, heard from Bluetooth device `device`.
    pub fn bluetooth_heard(&self, device: &str, data: &[u8]) {
        self.inner.heard(device, data);
    }

    /// Bluetooth connection `link` opened with `device`: one this device
    /// asked for (`outgoing`), or one another made to it.
    pub fn bluetooth_opened(&self, link: u64, device: &str, outgoing: bool) {
        self.inner.opened(link, device, outgoing);
    }

    /// `bytes` arrived on Bluetooth connection `link`, in order.
    pub fn bluetooth_received(&self, link: u64, bytes: &[u8]) {
        self.inner.received(link, bytes);
    }

    pub fn bluetooth_closed(&self, link: u64) {
        self.inner.closed(link);
    }

    /// The connection asked for to `device` won't open.
    pub fn bluetooth_failed(&self, device: &str) {
        self.inner.failed(device);
    }
}

impl Drop for Network {
    fn drop(&mut self) {
        self.inner.stopped.store(true, Ordering::Relaxed);
        for peer in self.inner.peers.lock().expect("peers").values() {
            peer.link.close();
        }
        if let Some(mdns) = &self.inner.mdns {
            let _ = mdns.daemon.shutdown();
        }
        self.inner.host.bluetooth_advertise(None);
        // The listener waits in accept: a connection of its own wakes it to
        // see it's stopped, and it's waited for, so the port is free after.
        let _ = TcpStream::connect_timeout(
            &SocketAddr::new(Ipv4Addr::LOCALHOST.into(), self.inner.port),
            CONNECT_TIMEOUT,
        );
        if let Some(listening) = self.inner.listener.lock().expect("listener").take() {
            let _ = listening.join();
        }
    }
}

impl Inner {
    fn device(&self) -> std::sync::MutexGuard<'_, Device> {
        self.device.lock().expect("device")
    }

    fn kept(&self) {
        let state = self.device().keep();
        self.host.keep(&state);
        self.host.changed();
        self.announce();
    }

    /// A pairing finished: keep it, and tell the other members.
    fn paired(self: &Arc<Self>, paired: Paired) -> Member {
        self.kept();
        self.send(paired.announce);
        paired.member
    }

    /// A pairing this device reached the other one for, at `place`: as
    /// [`Self::paired`], and a session opened there at once, rather than
    /// waiting to find it again.
    fn paired_at(self: &Arc<Self>, paired: Paired, place: Place) -> Member {
        let member = self.paired(paired);
        match place {
            Place::Network(address) => self.found(member.id(), address),
            Place::Bluetooth(device) => {
                self.bluetooth
                    .heard
                    .lock()
                    .expect("heard")
                    .insert(member.id(), device);
                self.reach(member.id());
            }
        }
        member
    }

    /// Show a pairing code's advertisement over Bluetooth until `until`, in
    /// place of this device's beacon.
    fn show(&self, data: Vec<u8>, until: i64) {
        *self.bluetooth.showing.lock().expect("showing") = Some((data, until));
        self.announce();
    }

    /// Announce this device: over Bluetooth, the code on show or its beacon
    /// as a member; on the network, its beacon. Nothing when it's in no
    /// group and shows no code.
    fn announce(&self) {
        let beacon = self.device().beacon(now());
        let showing = self
            .bluetooth
            .showing
            .lock()
            .expect("showing")
            .as_ref()
            .filter(|(_, until)| now() <= *until)
            .map(|(data, _)| data.clone());
        let advertised = showing.or_else(|| beacon.map(|b| advert(ADVERT_MEMBER, b)));
        let mut current = self.bluetooth.advertised.lock().expect("advertised");
        if *current != advertised {
            current.clone_from(&advertised);
            self.host.bluetooth_advertise(advertised);
        }
        drop(current);

        let Some(mdns) = &self.mdns else { return };
        let wanted = beacon.map(|b| format!("{}.{SERVICE}", hex(&b)));
        let mut current = mdns.member.lock().expect("member");
        if *current == wanted {
            return;
        }
        if let Some(old) = current.take() {
            let _ = mdns.daemon.unregister(&old);
        }
        let Some(beacon) = beacon else { return };
        let name = hex(&beacon);
        let registered = ServiceInfo::new(
            SERVICE,
            &name,
            &format!("ari-{name}.local."),
            (),
            self.port,
            HashMap::<String, String>::new(),
        )
        .map(ServiceInfo::enable_addr_auto)
        .and_then(|info| {
            let full = info.get_fullname().to_string();
            mdns.daemon.register(info).map(|()| full)
        });
        match registered {
            Ok(full) => *current = Some(full),
            Err(error) => self
                .host
                .log(&format!("couldn't announce on the network: {error}")),
        }
    }

    fn found(self: &Arc<Self>, id: DeviceId, address: SocketAddr) {
        self.found.lock().expect("found").insert(id, address);
        if !self.peers.lock().expect("peers").contains_key(&id) {
            self.reach(id);
        }
    }

    /// An advertisement heard over Bluetooth: for a search under way, and
    /// a member to reach if it's out of touch.
    fn heard(self: &Arc<Self>, device: &str, data: &[u8]) {
        let Some((&kind, rest)) = data.split_first() else {
            return;
        };
        let Ok(beacon) = <[u8; 8]>::try_from(rest) else {
            return;
        };
        for search in self.bluetooth.searches.lock().expect("searches").values() {
            if search.kind == kind && search.beacon.is_none_or(|wanted| wanted == beacon) {
                let _ = search.heard.send(device.to_string());
            }
        }
        if kind != ADVERT_MEMBER {
            return;
        }
        let Some(id) = self.device().recognise(&beacon, now()) else {
            return;
        };
        self.bluetooth
            .heard
            .lock()
            .expect("heard")
            .insert(id, device.to_string());
        if !self.peers.lock().expect("peers").contains_key(&id) {
            self.reach(id);
        }
    }

    /// The first Bluetooth device heard advertising `kind` (and `beacon`,
    /// if given) before `until`, but those in `except`.
    fn bluetooth_search(
        &self,
        kind: u8,
        beacon: Option<[u8; 8]>,
        until: Instant,
        except: &[String],
    ) -> Option<String> {
        let (heard, hearing) = mpsc::channel();
        let id = self.bluetooth.next_search.fetch_add(1, Ordering::Relaxed);
        self.bluetooth.searches.lock().expect("searches").insert(
            id,
            Search {
                kind,
                beacon,
                heard,
            },
        );
        self.scan(true);
        let mut found = None;
        while let Ok(device) = hearing.recv_timeout(until.saturating_duration_since(Instant::now()))
        {
            if !except.contains(&device) {
                found = Some(device);
                break;
            }
        }
        self.bluetooth
            .searches
            .lock()
            .expect("searches")
            .remove(&id);
        self.scan(false);
        found
    }

    /// A Bluetooth connection to `device`, asked of the frontend.
    fn bluetooth_link(&self, device: &str) -> Result<Link, Error> {
        let (waiting, opened) = mpsc::channel();
        self.bluetooth
            .asked
            .lock()
            .expect("asked")
            .insert(device.to_string(), waiting);
        self.host.bluetooth_connect(device);
        let link = opened.recv_timeout(BLUETOOTH_CONNECT_TIMEOUT);
        self.bluetooth.asked.lock().expect("asked").remove(device);
        link.unwrap_or_else(|_| {
            Err(Error::Link(format!(
                "the Bluetooth connection to {device} didn't open"
            )))
        })
    }

    /// A Bluetooth connection opened: one asked for goes to whoever asked;
    /// one another device made is answered like a device reaching this one
    /// on the network.
    fn opened(self: &Arc<Self>, id: u64, device: &str, outgoing: bool) {
        let (bytes, arriving) = mpsc::channel();
        self.bluetooth
            .links
            .lock()
            .expect("links")
            .insert(id, bytes);
        let link = Link::bluetooth(id, self.host.clone(), arriving);
        if !outgoing {
            let device = device.to_string();
            spawn("AriDevicesServe", Arc::downgrade(self), move |weak| {
                let Some(inner) = weak.upgrade() else { return };
                if let Err(error) = inner.serve(link) {
                    inner
                        .host
                        .log(&format!("{device} wasn't let in over Bluetooth: {error}"));
                }
            });
            return;
        }
        let waiting = self.bluetooth.asked.lock().expect("asked").remove(device);
        match waiting {
            Some(waiting) => {
                let _ = waiting.send(Ok(link));
            }
            // Asked for, then given up on.
            None => link.wire.close(),
        }
    }

    fn received(&self, link: u64, bytes: &[u8]) {
        let links = self.bluetooth.links.lock().expect("links");
        if let Some(sender) = links.get(&link) {
            let _ = sender.send(bytes.to_vec());
        }
    }

    fn closed(&self, link: u64) {
        self.bluetooth.links.lock().expect("links").remove(&link);
    }

    fn failed(&self, device: &str) {
        let waiting = self.bluetooth.asked.lock().expect("asked").remove(device);
        if let Some(waiting) = waiting {
            let _ = waiting.send(Err(Error::Link(format!("{device} wouldn't connect"))));
        }
    }

    /// Open a session with `id`: on the network where it was last found,
    /// else over Bluetooth where it was last heard. Off this thread.
    fn reach(self: &Arc<Self>, id: DeviceId) {
        let address = self.found.lock().expect("found").get(&id).copied();
        let device = self
            .bluetooth
            .heard
            .lock()
            .expect("heard")
            .get(&id)
            .cloned();
        if address.is_none() && device.is_none() {
            return;
        }
        if !self.reaching.lock().expect("reaching").insert(id) {
            return;
        }
        let weak = Arc::downgrade(self);
        spawn("AriDevicesReach", weak, move |weak| {
            let Some(inner) = weak.upgrade() else { return };
            let over_bluetooth = |device: &String| {
                inner
                    .bluetooth_link(device)
                    .and_then(|link| inner.connect(id, link))
            };
            let reached = match (&address, &device) {
                (Some(address), _) => reach(*address)
                    .and_then(Link::tcp)
                    .and_then(|link| inner.connect(id, link))
                    .or_else(|error| device.as_ref().map_or(Err(error), over_bluetooth)),
                (None, Some(device)) => over_bluetooth(device),
                (None, None) => unreachable!("checked above"),
            };
            inner.reaching.lock().expect("reaching").remove(&id);
            let mut retries = inner.retries.lock().expect("retries");
            match &reached {
                Ok(()) => {
                    retries.remove(&id);
                }
                Err(_) => {
                    let wait = backoff(retries.get(&id).map(|r| r.wait));
                    let next = Instant::now() + wait;
                    retries.insert(id, Retry { next, wait });
                }
            }
            drop(retries);
            if let Err(error) = reached {
                inner.host.log(&format!("couldn't reach {id}: {error}"));
            }
        });
    }

    fn connect(self: &Arc<Self>, id: DeviceId, mut link: Link) -> Result<(), Error> {
        let (connecting, first) = self.device().connect(id)?;
        link.wire.send(&first)?;
        let reply = link.incoming.next(Some(HANDSHAKE_TIMEOUT))?;
        let session = connecting.finish(&reply)?;
        self.open(link, session, false)
    }

    /// A session opened, `accepted` from a device that reached this one:
    /// send it everything held, and what was waiting, then read what the
    /// other member sends. One on Bluetooth also says where this device is on
    /// the network. One on the network takes over from a Bluetooth session,
    /// and the device that accepted it closes that: closed by the one that
    /// reached out, it could end before this one's network session opens,
    /// leaving it a moment with no session, in which it would reach out over
    /// Bluetooth again. The one that reached out is still reaching then, so
    /// it doesn't.
    fn open(self: &Arc<Self>, link: Link, session: Session, accepted: bool) -> Result<(), Error> {
        let id = session.peer();
        let Link {
            wire,
            incoming,
            bluetooth,
        } = link;
        let peer = Arc::new(Peer {
            link: wire,
            session: Mutex::new(session),
            bluetooth,
        });
        let previous = self.peers.lock().expect("peers").insert(id, peer.clone());
        if let Some(previous) = previous
            && previous.bluetooth
            && !bluetooth
            && accepted
        {
            previous.link.close();
        }
        let waiting = self
            .waiting
            .lock()
            .expect("waiting")
            .remove(&id)
            .unwrap_or_default();
        let records = self.device().records();
        for message in records.into_iter().chain(waiting) {
            peer.send(&message)?;
        }
        let addresses = self.addresses.lock().expect("addresses").clone();
        if bluetooth && !addresses.is_empty() {
            peer.send(&Message::Addresses(addresses))?;
        }
        let active = self.conversation.load(Ordering::Relaxed);
        peer.send(&Message::Conversation { active })?;
        let weak = Arc::downgrade(self);
        spawn("AriDevicesPeer", weak, move |weak| {
            read_peer(weak, id, peer, incoming)
        });
        Ok(())
    }

    /// Send each message on its member's session, or keep it for when one
    /// opens, trying to open one now.
    fn send(self: &Arc<Self>, outgoing: Vec<Outgoing>) {
        for Outgoing { to, message } in outgoing {
            let peer = self.peers.lock().expect("peers").get(&to).cloned();
            let sent = peer.is_some_and(|peer| peer.send(&message).is_ok());
            if !sent {
                self.peers.lock().expect("peers").remove(&to);
                self.waiting
                    .lock()
                    .expect("waiting")
                    .entry(to)
                    .or_default()
                    .push(message);
                self.reach(to);
            }
        }
    }

    fn receive(self: &Arc<Self>, from: DeviceId, message: Message) {
        match message {
            Message::Addresses(addresses) => {
                self.move_to_network(from, addresses);
                return;
            }
            Message::Wake(claim) => {
                let now = Instant::now();
                self.claims.lock().expect("claims").heard(from, claim, now);
                return;
            }
            Message::Conversation { active } => {
                let mut talking = self.talking.lock().expect("talking");
                if active {
                    talking.insert(from);
                } else {
                    talking.remove(&from);
                }
                return;
            }
            Message::Handoff { id, exchanges } => {
                self.handed_off(from, id, &exchanges);
                return;
            }
            Message::HandedOff { id } => {
                let mut handoffs = self.handoffs.lock().expect("handoffs");
                if handoffs.get(&id).is_some_and(|(to, _)| *to == from)
                    && let Some((_, waiting)) = handoffs.remove(&id)
                {
                    let _ = waiting.send(());
                }
                return;
            }
            Message::Unknown => return,
            Message::Member(_) | Message::BeaconKey { .. } => {}
        }
        let changed = self.device().receive(from, message);
        match changed {
            Ok(true) => self.kept(),
            Ok(false) => {}
            Err(error) => self
                .host
                .log(&format!("a message from {from} was refused: {error}")),
        }
        if !self.device().in_group() {
            // This device was removed: nobody is left to talk to. (One that
            // removed its last member is still in its group, and its
            // removal may still be on its way out.)
            for (_, peer) in self.peers.lock().expect("peers").drain() {
                peer.link.close();
            }
        }
    }

    fn hand_off(
        &self,
        to: DeviceId,
        exchanges: &[Exchange],
        wait: Duration,
    ) -> Result<(), HandoffError> {
        let peer = self
            .peers
            .lock()
            .expect("peers")
            .get(&to)
            .cloned()
            .ok_or(HandoffError::NotInTouch)?;
        let id = self.next_handoff.fetch_add(1, Ordering::Relaxed);
        let (answered, answer) = mpsc::channel();
        self.handoffs
            .lock()
            .expect("handoffs")
            .insert(id, (to, answered));
        let handed = send_handoff(&peer, id, exchanges).and_then(|()| {
            answer
                .recv_timeout(wait)
                .map_err(|_| HandoffError::NoAnswer)
        });
        self.handoffs.lock().expect("handoffs").remove(&id);
        handed
    }

    /// Member `from` handed this device a conversation: to the engine, then
    /// the host, and only then the answer, so the sender hears it arrived
    /// once it's on show.
    fn handed_off(&self, from: DeviceId, id: u64, exchanges: &[Exchange]) {
        let member = self
            .device()
            .paired()
            .into_iter()
            .find(|m| m.id() == from)
            .cloned();
        let Some(member) = member else { return };
        let adopt = self.adopt.lock().expect("adopt").clone();
        if let Some(adopt) = adopt {
            adopt(exchanges);
        }
        self.host.handed_off(&member, exchanges);
        let peer = self.peers.lock().expect("peers").get(&from).cloned();
        if let Some(Err(error)) = peer.map(|peer| peer.send(&Message::HandedOff { id })) {
            self.host.log(&format!(
                "couldn't tell {from} its handoff arrived: {error}"
            ));
        }
    }

    /// Member `id`, on a Bluetooth session, is at `addresses` on the network:
    /// open a session there if they answer, which takes over. Off this
    /// thread.
    fn move_to_network(self: &Arc<Self>, id: DeviceId, addresses: Vec<SocketAddr>) {
        let on_bluetooth = move |inner: &Inner| {
            inner
                .peers
                .lock()
                .expect("peers")
                .get(&id)
                .is_some_and(|peer| peer.bluetooth)
        };
        if addresses.is_empty() || !on_bluetooth(self) {
            return;
        }
        if !self.reaching.lock().expect("reaching").insert(id) {
            return;
        }
        // Both members try: the one with the later id waits, so it usually
        // finds the move already made by the other and a second network
        // session isn't opened.
        let wait = if self.device().id() > id {
            MOVE_WAIT
        } else {
            Duration::ZERO
        };
        spawn("AriDevicesMove", Arc::downgrade(self), move |weak| {
            thread::sleep(wait);
            let Some(inner) = weak.upgrade() else { return };
            let moved = if on_bluetooth(&inner) {
                reach_any(&addresses).and_then(|(stream, address)| {
                    inner.found.lock().expect("found").insert(id, address);
                    inner.connect(id, Link::tcp(stream)?)
                })
            } else {
                Ok(())
            };
            inner.reaching.lock().expect("reaching").remove(&id);
            if let Err(error) = moved {
                inner.host.log(&format!("{id} stays on Bluetooth: {error}"));
            }
        });
    }

    /// Tell members on Bluetooth sessions where this device is on the
    /// network, when that changes: one joining a network the other is on
    /// can then move their session there.
    fn tell_addresses(&self) {
        let mut addresses = local_addresses(self.port);
        addresses.sort();
        let mut told = self.addresses.lock().expect("addresses");
        if *told == addresses {
            return;
        }
        told.clone_from(&addresses);
        drop(told);
        if addresses.is_empty() {
            return;
        }
        let on_bluetooth: Vec<Arc<Peer>> = self
            .peers
            .lock()
            .expect("peers")
            .values()
            .filter(|peer| peer.bluetooth)
            .cloned()
            .collect();
        for peer in on_bluetooth {
            let _ = peer.send(&Message::Addresses(addresses.clone()));
        }
    }

    /// Answer a device that reached this one: a pairing, or a member's
    /// session. A typed short code is followed by its pairing on the same
    /// connection.
    fn serve(self: &Arc<Self>, mut link: Link) -> Result<(), Error> {
        loop {
            let first = link.incoming.next(Some(HANDSHAKE_TIMEOUT))?;
            let answer = self.device().answer(&first, now())?;
            match answer {
                Answer::Code { reply } => link.wire.send(&reply)?,
                Answer::Paired { paired, reply } => {
                    link.wire.send(&reply)?;
                    self.end_code();
                    self.paired(paired);
                    return Ok(());
                }
                Answer::Refused { reply } => return link.wire.send(&reply),
                Answer::Session { session, reply } => {
                    link.wire.send(&reply)?;
                    return self.open(link, session, true);
                }
            }
        }
    }

    /// One more reason to need multicast, or one fewer.
    fn listen(&self, on: bool) {
        if count(&self.listening, on) {
            self.host.discovering(on);
        }
    }

    /// One more reason to scan over Bluetooth, or one fewer.
    fn scan(&self, on: bool) {
        if count(&self.bluetooth.scanning, on) {
            self.host.bluetooth_scan(on);
        }
    }

    /// Look for members in bursts while `wanted`, on the network and over
    /// Bluetooth, the bursts further apart each time, and stop looking once
    /// nobody's out of touch.
    fn look(self: &Arc<Self>, wanted: bool) {
        let now = Instant::now();
        let mut looking = self.looking.lock().expect("looking");
        if looking.until.is_some_and(|until| now >= until || !wanted) {
            if let Some(mdns) = &self.mdns
                && looking.browsing
            {
                let _ = mdns.daemon.stop_browse(SERVICE);
                self.listen(false);
            }
            self.scan(false);
            looking.until = None;
            looking.browsing = false;
            looking.next = now + looking.wait;
            looking.wait = backoff(Some(looking.wait));
        }
        if !wanted {
            // So the next time a member goes, it's looked for at once.
            looking.next = now;
            looking.wait = FIRST_WAIT;
            return;
        }
        if looking.until.is_some() || now < looking.next {
            return;
        }
        looking.until = Some(now + BURST);
        self.scan(true);
        let Some(mdns) = &self.mdns else { return };
        self.listen(true);
        match mdns.daemon.browse(SERVICE) {
            Ok(members) => {
                looking.browsing = true;
                spawn("AriDevicesFind", Arc::downgrade(self), move |weak| {
                    find(weak, members)
                });
            }
            Err(error) => {
                self.listen(false);
                self.host
                    .log(&format!("couldn't look for members: {error}"));
            }
        }
    }

    /// Whether member `id` is due another try at reaching it.
    fn retry_due(&self, id: &DeviceId) -> bool {
        self.retries
            .lock()
            .expect("retries")
            .get(id)
            .is_none_or(|retry| Instant::now() >= retry.next)
    }

    /// Stop showing a code: it's been used, or it's run out.
    fn end_code(&self) {
        self.bluetooth.showing.lock().expect("showing").take();
        self.announce();
        let Some(mdns) = &self.mdns else { return };
        if let Some((full, _)) = mdns.pairing.lock().expect("pairing").take() {
            let _ = mdns.daemon.unregister(&full);
        }
    }
}

impl Peer {
    /// Seal and send under one lock: frames have to arrive in the order
    /// they were sealed, and two threads sending at once would interleave.
    fn send(&self, message: &Message) -> Result<(), Error> {
        let mut session = self.session.lock().expect("session");
        let frame = session.seal(message)?;
        self.link.send(&frame)
    }
}

/// Send handoff `id` on `peer`: the newest of `exchanges` that fit one
/// message.
fn send_handoff(peer: &Peer, id: u64, exchanges: &[Exchange]) -> Result<(), HandoffError> {
    let mut oldest = 0;
    loop {
        let message = Message::Handoff {
            id,
            exchanges: exchanges[oldest..].to_vec(),
        };
        match peer.send(&message) {
            Ok(()) => return Ok(()),
            Err(Error::TooLarge) if oldest + 1 < exchanges.len() => oldest += 1,
            Err(Error::TooLarge) => return Err(HandoffError::TooLarge),
            Err(_) => return Err(HandoffError::NotInTouch),
        }
    }
}

/// Count one more reason, or one fewer: whether that's the first or the
/// last, so the host is told.
fn count(reasons: &Mutex<u32>, on: bool) -> bool {
    let mut reasons = reasons.lock().expect("reasons");
    let before = *reasons;
    *reasons = if on {
        before + 1
    } else {
        before.saturating_sub(1)
    };
    (before == 0) != (*reasons == 0)
}

/// Wait for devices reaching this one, until the link stops.
fn listen(weak: Weak<Inner>, listener: TcpListener) {
    loop {
        let accepted = listener.accept();
        let Some(inner) = weak
            .upgrade()
            .filter(|i| !i.stopped.load(Ordering::Relaxed))
        else {
            return;
        };
        match accepted {
            Ok((stream, from)) => {
                spawn("AriDevicesServe", Arc::downgrade(&inner), move |weak| {
                    let Some(inner) = weak.upgrade() else { return };
                    let served = stream
                        .set_nodelay(true)
                        .map_err(link)
                        .and_then(|()| Link::tcp(stream))
                        .and_then(|link| inner.serve(link));
                    if let Err(error) = served {
                        inner
                            .host
                            .log(&format!("a device at {from} wasn't let in: {error}"));
                    }
                });
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => {
                inner.host.log(&format!("the listener failed: {error}"));
                return;
            }
        }
    }
}

fn read_peer(weak: Weak<Inner>, id: DeviceId, peer: Arc<Peer>, mut incoming: Box<dyn Incoming>) {
    loop {
        let message = incoming
            .next(None)
            .and_then(|frame| peer.session.lock().expect("session").open(&frame));
        let Some(inner) = weak.upgrade() else { return };
        match message {
            Ok(message) => inner.receive(id, message),
            Err(_) => {
                let mut peers = inner.peers.lock().expect("peers");
                if peers.get(&id).is_some_and(|p| Arc::ptr_eq(p, &peer)) {
                    peers.remove(&id);
                    drop(peers);
                    // Out of touch, it's no longer in a conversation here.
                    inner.talking.lock().expect("talking").remove(&id);
                }
                return;
            }
        }
    }
}

/// Members found during one burst of looking, until it's stopped.
fn find(weak: Weak<Inner>, members: mdns_sd::Receiver<ServiceEvent>) {
    while let Ok(event) = members.recv() {
        let Some(inner) = weak.upgrade() else { return };
        let service = match event {
            ServiceEvent::ServiceResolved(service) => service,
            ServiceEvent::SearchStopped(_) => return,
            _ => continue,
        };
        let name = mdns_sd::instance_name_unescaped(&service.fullname);
        let Some(heard) = from_hex::<8>(&name) else {
            continue;
        };
        let Some(id) = inner.device().recognise(&heard, now()) else {
            continue;
        };
        if let Some(ip) = service.get_addresses_v4().into_iter().next() {
            inner.found(id, SocketAddr::new(IpAddr::V4(ip), service.port));
        }
    }
}

/// Renew what's announced as the beacon changes, end a code on show that's
/// run out, and look for and try the members out of touch.
fn tick(weak: Weak<Inner>) {
    loop {
        let Some(inner) = weak
            .upgrade()
            .filter(|i| !i.stopped.load(Ordering::Relaxed))
        else {
            return;
        };
        let ended = inner
            .bluetooth
            .showing
            .lock()
            .expect("showing")
            .as_ref()
            .is_some_and(|(_, until)| now() > *until);
        if ended {
            inner.end_code();
        }
        inner.announce();
        inner.tell_addresses();
        let paired: Vec<DeviceId> = inner.device().paired().iter().map(|m| m.id()).collect();
        let out_of_touch: Vec<DeviceId> = {
            let peers = inner.peers.lock().expect("peers");
            paired
                .into_iter()
                .filter(|id| !peers.contains_key(id))
                .collect()
        };
        inner.look(!out_of_touch.is_empty());
        for id in out_of_touch {
            if inner.retry_due(&id) {
                inner.reach(id);
            }
        }
        drop(inner);
        thread::sleep(TICK);
    }
}

/// The wait after `previous`: the first, or double it, up to the longest.
fn backoff(previous: Option<Duration>) -> Duration {
    previous.map_or(FIRST_WAIT, |wait| (wait * 2).min(LONGEST_WAIT))
}

/// Ari's Bluetooth service data: what kind of advertisement, and its beacon.
fn advert(kind: u8, beacon: [u8; 8]) -> Vec<u8> {
    let mut data = vec![kind];
    data.extend(beacon);
    data
}

fn spawn(name: &str, weak: Weak<Inner>, run: impl FnOnce(Weak<Inner>) + Send + 'static) {
    let log = weak.clone();
    let spawned = thread::Builder::new()
        .name(name.into())
        .spawn(move || run(weak));
    if let (Err(error), Some(inner)) = (spawned, log.upgrade()) {
        inner.host.log(&format!("couldn't start a thread: {error}"));
    }
}

fn reach(address: SocketAddr) -> Result<TcpStream, Error> {
    let stream = TcpStream::connect_timeout(&address, CONNECT_TIMEOUT).map_err(link)?;
    stream.set_nodelay(true).map_err(link)?;
    Ok(stream)
}

/// The first of `addresses` that answers, and the connection to it.
fn reach_any(addresses: &[SocketAddr]) -> Result<(TcpStream, SocketAddr), Error> {
    let mut last = Error::Link("the code lists no addresses".into());
    for address in addresses {
        match reach(*address) {
            Ok(stream) => return Ok((stream, *address)),
            Err(error) => last = error,
        }
    }
    Err(last)
}

/// This device's addresses on the local network, at `port`.
fn local_addresses(port: u16) -> Vec<SocketAddr> {
    let mut addresses: Vec<SocketAddr> = if_addrs::get_if_addrs()
        .unwrap_or_default()
        .into_iter()
        .filter(|interface| !interface.is_loopback())
        .filter_map(|interface| match interface.addr {
            if_addrs::IfAddr::V4(v4) => Some(SocketAddr::new(IpAddr::V4(v4.ip), port)),
            if_addrs::IfAddr::V6(_) => None,
        })
        .collect();
    addresses.sort();
    addresses
}

fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

fn link(error: impl std::fmt::Display) -> Error {
    Error::Link(error.to_string())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, AtomicUsize};

    use super::*;
    use crate::Kind;
    use crate::vote::Outcome;

    #[derive(Default)]
    struct Recorder {
        kept: Mutex<Option<String>>,
        changes: AtomicUsize,
        /// The conversations handed to this device, and who from.
        handed: Mutex<Vec<(String, Vec<Exchange>)>>,
    }

    impl Host for Recorder {
        fn keep(&self, state: &str) {
            *self.kept.lock().unwrap() = Some(state.into());
        }

        fn changed(&self) {
            self.changes.fetch_add(1, Ordering::Relaxed);
        }

        fn log(&self, _: &str) {}

        fn handed_off(&self, from: &Member, exchanges: &[Exchange]) {
            self.handed
                .lock()
                .unwrap()
                .push((from.name.clone(), exchanges.to_vec()));
        }
    }

    /// A device on the network, with no DNS-SD: the tests say who's where.
    fn network(name: &str, kind: Kind) -> (Network, Arc<Recorder>) {
        let host = Arc::new(Recorder::default());
        let device = Device::new(name, kind).unwrap();
        (Network::start(device, host.clone(), false).unwrap(), host)
    }

    fn here(network: &Network) -> SocketAddr {
        SocketAddr::new(Ipv4Addr::LOCALHOST.into(), network.port())
    }

    fn id(network: &Network) -> DeviceId {
        network.device(Device::id)
    }

    fn names(network: &Network) -> Vec<String> {
        let mut names: Vec<String> =
            network.device(|d| d.paired().iter().map(|m| m.name.clone()).collect());
        names.sort();
        names
    }

    /// Whether `done` comes true within five seconds.
    fn eventually(done: impl Fn() -> bool) -> bool {
        (0..100).any(|_| {
            if done() {
                return true;
            }
            thread::sleep(Duration::from_millis(50));
            false
        })
    }

    /// A laptop and a phone paired by the laptop's QR code, not yet in touch.
    fn paired() -> ((Network, Arc<Recorder>), (Network, Arc<Recorder>)) {
        let (laptop, phone) = (
            network("Laptop", Kind::Computer),
            network("Pixel", Kind::Phone),
        );
        let mut invite = laptop.0.invite().unwrap();
        invite.addresses = vec![here(&laptop.0)];
        phone.0.pair(&invite).unwrap();
        assert!(eventually(|| names(&laptop.0) == ["Pixel"]));
        (laptop, phone)
    }

    #[test]
    fn a_phone_pairs_with_a_laptop_s_qr_code_over_the_network() {
        let ((laptop, laptop_host), (phone, phone_host)) = paired();

        assert_eq!(names(&phone), ["Laptop"]);
        // Kept just after the pairing shows.
        let kept_paired = |host: &Recorder| {
            host.kept
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|kept| Device::restore(kept).unwrap().paired().len() == 1)
        };
        assert!(eventually(
            || kept_paired(&laptop_host) && kept_paired(&phone_host)
        ));
        assert!(laptop_host.changes.load(Ordering::Relaxed) > 0);
        assert!(phone_host.changes.load(Ordering::Relaxed) > 0);
        // The phone reached the laptop to pair, so it opens a session there.
        assert!(eventually(
            || phone.connected() == [id(&laptop)] && laptop.connected() == [id(&phone)]
        ));
    }

    #[test]
    fn members_that_find_each_other_hear_each_other_s_changes() {
        let ((laptop, _), (phone, _)) = paired();
        phone.found(id(&laptop), here(&laptop));
        assert!(eventually(
            || phone.connected() == [id(&laptop)] && laptop.connected() == [id(&phone)]
        ));

        phone.rename("Keith's Pixel");
        assert!(eventually(|| names(&laptop) == ["Keith's Pixel"]));
        laptop.rename("Keith's laptop");
        assert!(eventually(|| names(&phone) == ["Keith's laptop"]));
    }

    #[test]
    fn what_a_member_missed_while_it_was_off_reaches_it_when_they_meet_again() {
        let ((laptop, _), (phone, phone_host)) = paired();
        assert!(eventually(|| laptop.connected().len() == 1));
        let kept = phone_host.kept.lock().unwrap().clone().unwrap();
        drop(phone);
        assert!(eventually(|| laptop.connected().is_empty()));

        laptop.rename("Keith's laptop");
        let phone = Network::start(Device::restore(&kept).unwrap(), phone_host, false).unwrap();
        assert_eq!(names(&phone), ["Laptop"]);
        phone.found(id(&laptop), here(&laptop));
        assert!(eventually(|| names(&phone) == ["Keith's laptop"]));
    }

    #[test]
    fn a_removed_phone_hears_it_and_leaves() {
        let ((laptop, _), (phone, phone_host)) = paired();
        phone.found(id(&laptop), here(&laptop));
        assert!(eventually(|| laptop.connected() == [id(&phone)]));

        laptop.remove(id(&phone)).unwrap();
        assert!(names(&laptop).is_empty());
        assert!(eventually(|| names(&phone).is_empty()));
        let kept = phone_host.kept.lock().unwrap().clone().unwrap();
        assert!(Device::restore(&kept).unwrap().paired().is_empty());
    }

    /// Paired, and a session open between them.
    fn in_touch() -> ((Network, Arc<Recorder>), (Network, Arc<Recorder>)) {
        let ((laptop, laptop_host), (phone, phone_host)) = paired();
        assert!(eventually(
            || phone.connected() == [id(&laptop)] && laptop.connected() == [id(&phone)]
        ));
        ((laptop, laptop_host), (phone, phone_host))
    }

    fn claim(clarity: f32) -> Claim {
        Claim {
            in_use: false,
            clarity,
        }
    }

    #[test]
    fn members_in_touch_vote_on_a_wake_and_agree() {
        let ((laptop, _), (phone, _)) = in_touch();
        let on_laptop = laptop.claim_wake(claim(8.0)).unwrap();
        let on_phone = phone.claim_wake(claim(20.0)).unwrap();
        assert!(eventually(|| on_laptop.decide()
            == Outcome::Lost {
                to: id(&phone),
                conversation: false
            }));
        assert!(eventually(
            || on_phone.decide() == Outcome::Won { rivals: 1 }
        ));
    }

    #[test]
    fn a_device_with_no_member_in_touch_has_no_vote() {
        let (alone, _) = network("Laptop", Kind::Computer);
        assert!(alone.claim_wake(claim(8.0)).is_none());

        let ((laptop, _), (phone, _)) = in_touch();
        drop(phone);
        assert!(eventually(|| laptop.connected().is_empty()));
        assert!(laptop.claim_wake(claim(8.0)).is_none());
    }

    #[test]
    fn a_member_in_a_conversation_wins_every_vote_while_it_lasts() {
        let ((laptop, _), (phone, _)) = in_touch();
        let busy = Outcome::Lost {
            to: id(&phone),
            conversation: true,
        };
        phone.set_conversation(true);
        assert!(eventually(|| laptop
            .claim_wake(claim(40.0))
            .is_some_and(|ballot| ballot.decide() == busy)));
        phone.set_conversation(false);
        assert!(eventually(|| laptop.claim_wake(claim(40.0)).is_some_and(
            |ballot| ballot.decide() == Outcome::Won { rivals: 0 }
        )));
    }

    #[test]
    fn a_member_coming_into_touch_hears_of_a_conversation_under_way() {
        let ((laptop, laptop_host), (phone, _)) = in_touch();
        let kept = laptop_host.kept.lock().unwrap().clone().unwrap();
        drop(laptop);
        assert!(eventually(|| phone.connected().is_empty()));
        phone.set_conversation(true);

        let laptop = Network::start(Device::restore(&kept).unwrap(), laptop_host, false).unwrap();
        phone.found(id(&laptop), here(&laptop));
        let busy = Outcome::Lost {
            to: id(&phone),
            conversation: true,
        };
        assert!(eventually(|| laptop
            .claim_wake(claim(40.0))
            .is_some_and(|ballot| ballot.decide() == busy)));
    }

    fn exchange(n: usize, answer_bytes: usize) -> Exchange {
        Exchange {
            user: format!("question {n}"),
            answer: "a".repeat(answer_bytes),
            markdown: None,
        }
    }

    #[test]
    fn a_handoff_reaches_the_member_which_shows_it_then_says_so() {
        let ((laptop, _), (phone, phone_host)) = in_touch();
        let adopted = Arc::new(Mutex::new(Vec::new()));
        {
            let adopted = adopted.clone();
            phone.on_handoff(move |exchanges| adopted.lock().unwrap().extend_from_slice(exchanges));
        }
        let exchanges = vec![Exchange {
            user: "suggest three books about the sea".into(),
            answer: "Moby-Dick, The Old Man and the Sea, and The Sea Around Us.".into(),
            markdown: Some(
                "1. *Moby-Dick*\n2. *The Old Man and the Sea*\n3. *The Sea Around Us*".into(),
            ),
        }];
        assert_eq!(laptop.hand_off(id(&phone), &exchanges), Ok(()));
        assert_eq!(*adopted.lock().unwrap(), exchanges);
        assert_eq!(
            *phone_host.handed.lock().unwrap(),
            [("Laptop".to_string(), exchanges)]
        );
    }

    #[test]
    fn a_handoff_to_a_member_out_of_touch_fails_at_once() {
        let ((laptop, _), (phone, _)) = in_touch();
        let to = id(&phone);
        drop(phone);
        assert!(eventually(|| laptop.connected().is_empty()));
        let started = Instant::now();
        assert_eq!(
            laptop.hand_off(to, &[exchange(0, 10)]),
            Err(HandoffError::NotInTouch)
        );
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn a_handoff_not_answered_in_time_fails_and_its_late_answer_is_passed_over() {
        let ((laptop, _), (phone, _)) = in_touch();
        phone.on_handoff(|_| thread::sleep(Duration::from_millis(500)));
        assert_eq!(
            laptop
                .inner
                .hand_off(id(&phone), &[exchange(0, 10)], Duration::from_millis(100)),
            Err(HandoffError::NoAnswer)
        );
        // The first handoff's answer comes while this one waits, and isn't
        // taken for this one's.
        let started = Instant::now();
        assert_eq!(laptop.hand_off(id(&phone), &[exchange(1, 10)]), Ok(()));
        assert!(started.elapsed() >= Duration::from_millis(500));
    }

    #[test]
    fn a_conversation_too_long_for_one_message_leaves_its_oldest_exchanges_out() {
        let ((laptop, _), (phone, phone_host)) = in_touch();
        // Twice what one message holds.
        let exchanges: Vec<Exchange> = (0..20).map(|n| exchange(n, 6_000)).collect();
        assert_eq!(laptop.hand_off(id(&phone), &exchanges), Ok(()));
        let handed = phone_host.handed.lock().unwrap();
        assert_eq!(handed.len(), 1);
        assert_eq!(handed[0].1, exchanges[10..]);
    }

    #[test]
    fn an_exchange_too_long_for_one_message_isn_t_handed_off() {
        let ((laptop, _), (phone, phone_host)) = in_touch();
        assert_eq!(
            laptop.hand_off(id(&phone), &[exchange(0, 70_000)]),
            Err(HandoffError::TooLarge)
        );
        // The session still works.
        assert_eq!(laptop.hand_off(id(&phone), &[exchange(1, 10)]), Ok(()));
        assert_eq!(phone_host.handed.lock().unwrap().len(), 1);
    }

    #[test]
    fn waits_double_from_half_a_minute_to_five_minutes() {
        let mut waits = vec![backoff(None)];
        for _ in 0..5 {
            waits.push(backoff(waits.last().copied()));
        }
        let secs: Vec<u64> = waits.iter().map(Duration::as_secs).collect();
        assert_eq!(secs, [30, 60, 120, 240, 300, 300]);
    }

    #[test]
    fn a_restarted_device_listens_where_it_did_before() {
        let (laptop, host) = network("Laptop", Kind::Computer);
        let port = laptop.port();
        let kept = host.kept.lock().unwrap().clone().unwrap();
        assert_eq!(Device::restore(&kept).unwrap().port(), Some(port));
        drop(laptop);

        let again = Network::start(Device::restore(&kept).unwrap(), host, false).unwrap();
        assert_eq!(again.port(), port);
    }

    #[test]
    fn a_device_whose_port_is_taken_listens_elsewhere_and_keeps_that() {
        let (laptop, host) = network("Laptop", Kind::Computer);
        let kept = host.kept.lock().unwrap().clone().unwrap();
        // The laptop still holds its port, so a copy of it can't.
        let copy = Network::start(Device::restore(&kept).unwrap(), host.clone(), false).unwrap();
        assert_ne!(copy.port(), laptop.port());
        let kept = host.kept.lock().unwrap().clone().unwrap();
        assert_eq!(Device::restore(&kept).unwrap().port(), Some(copy.port()));
    }

    #[test]
    fn two_computers_pair_by_a_short_code_over_the_network() {
        let ((desktop, _), (laptop, _)) = (
            network("Desktop", Kind::Computer),
            network("Laptop", Kind::Computer),
        );
        let code = desktop.offer_code().unwrap();
        let member = laptop.pair_by_code_at(&code, &[here(&desktop)]).unwrap();

        assert_eq!(member.name, "Desktop");
        assert_eq!(names(&laptop), ["Desktop"]);
        assert!(eventually(|| names(&desktop) == ["Laptop"]));
    }

    #[test]
    fn a_wrong_short_code_pairs_nothing_over_the_network() {
        let ((desktop, _), (laptop, _)) = (
            network("Desktop", Kind::Computer),
            network("Laptop", Kind::Computer),
        );
        let code = desktop.offer_code().unwrap();
        let wrong = if code == "00000000" {
            "11111111"
        } else {
            "00000000"
        };
        assert!(laptop.pair_by_code_at(wrong, &[here(&desktop)]).is_err());
        assert!(names(&laptop).is_empty() && names(&desktop).is_empty());
    }

    /// The air between test devices' Bluetooth radios: what each one
    /// advertises, and the connections between them, carrying bytes as the
    /// frontends do.
    #[derive(Default)]
    struct Air {
        devices: Mutex<HashMap<String, Weak<Inner>>>,
        adverts: Mutex<HashMap<String, Vec<u8>>>,
        /// Each end of a connection, and the other end.
        routes: Mutex<HashMap<u64, (String, u64)>>,
        next: AtomicU64,
    }

    impl Air {
        fn device(&self, name: &str) -> Option<Arc<Inner>> {
            self.devices.lock().unwrap().get(name)?.upgrade()
        }
    }

    /// A test device's host, with a radio on [`Air`].
    struct Radio {
        name: String,
        air: Arc<Air>,
        recorder: Recorder,
        scanning: Arc<AtomicBool>,
    }

    impl Host for Radio {
        fn keep(&self, state: &str) {
            self.recorder.keep(state);
        }

        fn changed(&self) {
            self.recorder.changed();
        }

        fn log(&self, _: &str) {}

        fn bluetooth_advertise(&self, data: Option<Vec<u8>>) {
            let mut adverts = self.air.adverts.lock().unwrap();
            match data {
                Some(data) => adverts.insert(self.name.clone(), data),
                None => adverts.remove(&self.name),
            };
        }

        fn bluetooth_scan(&self, on: bool) {
            self.scanning.store(on, Ordering::Relaxed);
            if !on {
                return;
            }
            let (air, name, scanning) =
                (self.air.clone(), self.name.clone(), self.scanning.clone());
            thread::spawn(move || {
                while scanning.load(Ordering::Relaxed) {
                    let heard: Vec<_> = air.adverts.lock().unwrap().clone().into_iter().collect();
                    let Some(me) = air.device(&name) else { return };
                    for (other, data) in heard.into_iter().filter(|(other, _)| *other != name) {
                        me.heard(&other, &data);
                    }
                    drop(me);
                    thread::sleep(Duration::from_millis(50));
                }
            });
        }

        fn bluetooth_connect(&self, device: &str) {
            let (air, name, device) = (self.air.clone(), self.name.clone(), device.to_string());
            thread::spawn(move || {
                let (Some(me), Some(other)) = (air.device(&name), air.device(&device)) else {
                    if let Some(me) = air.device(&name) {
                        me.failed(&device);
                    }
                    return;
                };
                let mine = air.next.fetch_add(2, Ordering::Relaxed);
                let theirs = mine + 1;
                {
                    let mut routes = air.routes.lock().unwrap();
                    routes.insert(mine, (device.clone(), theirs));
                    routes.insert(theirs, (name.clone(), mine));
                }
                other.opened(theirs, &name, false);
                me.opened(mine, &device, true);
            });
        }

        fn bluetooth_send(&self, link: u64, bytes: &[u8]) {
            let route = self.air.routes.lock().unwrap().get(&link).cloned();
            if let Some((other, their_link)) = route
                && let Some(other) = self.air.device(&other)
            {
                other.received(their_link, bytes);
            }
        }

        fn bluetooth_close(&self, link: u64) {
            let route = self.air.routes.lock().unwrap().remove(&link);
            if let Some((other, their_link)) = route {
                self.air.routes.lock().unwrap().remove(&their_link);
                if let Some(other) = self.air.device(&other) {
                    other.closed(their_link);
                }
            }
            if let Some(me) = self.air.device(&self.name) {
                me.closed(link);
            }
        }
    }

    /// A device with a radio on `air`, and no DNS-SD.
    fn radio(air: &Arc<Air>, name: &str, kind: Kind) -> (Network, Arc<Radio>) {
        radio_from(air, Device::new(name, kind).unwrap())
    }

    fn radio_from(air: &Arc<Air>, device: Device) -> (Network, Arc<Radio>) {
        let host = Arc::new(Radio {
            name: device.name().to_string(),
            air: air.clone(),
            recorder: Recorder::default(),
            scanning: Arc::default(),
        });
        let network = Network::start(device, host.clone(), false).unwrap();
        air.devices
            .lock()
            .unwrap()
            .insert(host.name.clone(), Arc::downgrade(&network.inner));
        (network, host)
    }

    #[test]
    fn a_phone_pairs_over_bluetooth_when_the_network_can_t_reach_the_laptop() {
        let air = Arc::new(Air::default());
        let ((laptop, _), (phone, _)) = (
            radio(&air, "Laptop", Kind::Computer),
            radio(&air, "Pixel", Kind::Phone),
        );
        let mut invite = laptop.invite().unwrap();
        invite.addresses.clear();

        let member = phone.pair(&invite).unwrap();
        assert_eq!(member.name, "Laptop");
        assert!(eventually(|| names(&laptop) == ["Pixel"]));
        // The phone found the laptop over Bluetooth, so it opens a session
        // there, and the laptop goes back to advertising as a member.
        assert!(eventually(
            || phone.connected() == [id(&laptop)] && laptop.connected() == [id(&phone)]
        ));
        phone.rename("Keith's Pixel");
        assert!(eventually(|| names(&laptop) == ["Keith's Pixel"]));
    }

    #[test]
    fn a_session_on_bluetooth_moves_to_the_network_when_it_can() {
        // The members tell each other their real addresses: none, and there's
        // nowhere to move to.
        if local_addresses(0).is_empty() {
            return;
        }
        let air = Arc::new(Air::default());
        let ((laptop, _), (phone, _)) = (
            radio(&air, "Laptop", Kind::Computer),
            radio(&air, "Pixel", Kind::Phone),
        );
        let mut invite = laptop.invite().unwrap();
        invite.addresses.clear();
        phone.pair(&invite).unwrap();

        // Paired and in touch over Bluetooth, then the session moves to the
        // network and the Bluetooth connection closes.
        let on_bluetooth = |network: &Network| {
            network
                .inner
                .peers
                .lock()
                .unwrap()
                .values()
                .any(|peer| peer.bluetooth)
        };
        assert!(eventually(|| {
            phone.connected() == [id(&laptop)]
                && laptop.connected() == [id(&phone)]
                && air.routes.lock().unwrap().is_empty()
                && !on_bluetooth(&phone)
                && !on_bluetooth(&laptop)
        }));
        phone.rename("Keith's Pixel");
        assert!(eventually(|| names(&laptop) == ["Keith's Pixel"]));
    }

    #[test]
    fn members_out_of_touch_find_each_other_over_bluetooth() {
        let air = Arc::new(Air::default());
        let ((laptop, _), (phone, phone_host)) = (
            radio(&air, "Laptop", Kind::Computer),
            radio(&air, "Pixel", Kind::Phone),
        );
        let mut invite = laptop.invite().unwrap();
        invite.addresses = vec![here(&laptop)];
        phone.pair(&invite).unwrap();
        assert!(eventually(|| laptop.connected().len() == 1));

        // The phone restarts knowing nowhere on the network to find the
        // laptop: it looks, and hears it over Bluetooth.
        let kept = phone_host.recorder.kept.lock().unwrap().clone().unwrap();
        drop(phone);
        assert!(eventually(|| laptop.connected().is_empty()));
        laptop.rename("Keith's laptop");
        let (phone, _) = radio_from(&air, Device::restore(&kept).unwrap());
        assert!(eventually(|| names(&phone) == ["Keith's laptop"]));
        // The session may be moving to the network just now, with a moment
        // between the Bluetooth one closing and the network one opening.
        assert!(eventually(|| phone.connected() == [id(&laptop)]));
    }

    #[test]
    fn two_computers_pair_by_a_short_code_over_bluetooth() {
        let air = Arc::new(Air::default());
        let ((desktop, _), (laptop, _)) = (
            radio(&air, "Desktop", Kind::Computer),
            radio(&air, "Laptop", Kind::Computer),
        );
        let code = desktop.offer_code().unwrap();
        let member = laptop.pair_by_code(&code).unwrap();
        assert_eq!(member.name, "Desktop");
        assert!(eventually(|| names(&desktop) == ["Laptop"]));
    }

    #[test]
    fn nobody_advertises_until_it_s_in_a_group_or_showing_a_code() {
        let air = Arc::new(Air::default());
        let (laptop, _) = radio(&air, "Laptop", Kind::Computer);
        assert!(air.adverts.lock().unwrap().is_empty());
        let invite = laptop.invite().unwrap();
        assert_eq!(
            air.adverts.lock().unwrap()["Laptop"],
            advert(ADVERT_PAIRING, invite.beacon())
        );
    }
}
