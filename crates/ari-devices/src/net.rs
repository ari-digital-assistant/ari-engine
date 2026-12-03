//! The local-network link: a TCP listener for other devices to reach this
//! one, DNS-SD so members find each other, and the sessions between them.
//!
//! Each member announces itself as `_ari._tcp`, named by its beacon, which
//! only the group can read; a device showing a short code also announces
//! `_ari-pair._tcp` while the code lasts. When a session opens, each side
//! sends every record it holds, so whatever one missed while they were apart
//! reaches it then. Frames are a two-byte length and the bytes.
//!
//! Everything blocks: [`Network`] runs its own threads, and a frontend calls
//! [`Network::pair`] and [`Network::pair_by_code`] off its main loop.

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use mdns_sd::{ServiceDaemon, ServiceEvent, ServiceInfo};

use crate::bytes::{self, from_hex, hex};
use crate::device::INVITE_MS;
use crate::{Answer, Device, DeviceId, Error, Invite, Member, Message, Outgoing, Paired, Session};

const SERVICE: &str = "_ari._tcp.local.";
const PAIRING: &str = "_ari-pair._tcp.local.";

const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
/// How long a handshake waits for the other device's frame.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
/// How long typing a code looks for devices showing one.
const LOOK_FOR_CODES: Duration = Duration::from_secs(3);
/// How often members out of touch are tried again, and the announcement
/// renewed when the beacon changes.
const TICK: Duration = Duration::from_secs(30);

/// What the link tells the frontend.
pub trait Host: Send + Sync {
    /// The device changed: keep `state` with the other secrets.
    fn keep(&self, state: &str);
    /// The paired devices changed: who they are, or their names.
    fn changed(&self);
    fn log(&self, message: &str);
}

/// The local-network link, running until it's dropped.
pub struct Network {
    inner: Arc<Inner>,
}

struct Inner {
    device: Mutex<Device>,
    host: Arc<dyn Host>,
    port: u16,
    /// Members with a session open, and the session to send on.
    peers: Mutex<HashMap<DeviceId, Arc<Peer>>>,
    /// Where each member was last found.
    found: Mutex<HashMap<DeviceId, SocketAddr>>,
    /// Messages for members out of touch, sent when a session opens.
    waiting: Mutex<HashMap<DeviceId, Vec<Message>>>,
    mdns: Option<Mdns>,
    stopped: AtomicBool,
}

struct Peer {
    stream: TcpStream,
    session: Mutex<Session>,
}

struct Mdns {
    daemon: ServiceDaemon,
    /// The full names announced now: this device as a member, and its
    /// short code while one is on show.
    member: Mutex<Option<String>>,
    pairing: Mutex<Option<(String, i64)>>,
}

impl Network {
    /// Start listening for other devices, and, with `discover`, announcing
    /// this one and looking for members with DNS-SD.
    pub fn start(device: Device, host: Arc<dyn Host>, discover: bool) -> Result<Self, Error> {
        let listener = TcpListener::bind((Ipv4Addr::UNSPECIFIED, 0)).map_err(link)?;
        listener.set_nonblocking(true).map_err(link)?;
        let port = listener.local_addr().map_err(link)?.port();
        let mdns = if discover {
            Some(Mdns {
                daemon: ServiceDaemon::new().map_err(link)?,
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
            mdns,
            stopped: AtomicBool::new(false),
        });
        spawn("AriDevicesListen", Arc::downgrade(&inner), move |weak| {
            listen(weak, listener)
        });
        if let Some(mdns) = &inner.mdns {
            let members = mdns.daemon.browse(SERVICE).map_err(link)?;
            spawn("AriDevicesFind", Arc::downgrade(&inner), move |weak| {
                find(weak, members)
            });
            inner.announce();
        }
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

    /// A QR code to show, listing this device's addresses on the network.
    pub fn invite(&self) -> Result<Invite, Error> {
        let addresses = local_addresses(self.inner.port);
        self.inner.device().invite(addresses, now())
    }

    /// A short code to show, announced on the network while it lasts.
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
        Ok(code)
    }

    /// Pair with the device whose QR code was scanned, at one of the
    /// addresses it lists. The device it paired with.
    pub fn pair(&self, invite: &Invite) -> Result<Member, Error> {
        let (mut stream, address) = reach_any(&invite.addresses)?;
        let (scanning, first) = self.inner.device().scan(invite)?;
        write_frame(&mut stream, &first)?;
        let reply = read_frame(&mut stream)?;
        let paired = self.inner.device().finish_scan(scanning, &reply)?;
        Ok(self.inner.paired_at(paired, address))
    }

    /// Pair by the short code typed, with whichever device showing one on
    /// the network it's for.
    pub fn pair_by_code(&self, typed: &str) -> Result<Member, Error> {
        // Before looking: a mistyped code is said so at once.
        crate::shortcode::digits(typed)?;
        let mdns = self
            .inner
            .mdns
            .as_ref()
            .ok_or_else(|| Error::Link("not looking on the network".into()))?;
        let offers = mdns.daemon.browse(PAIRING).map_err(link)?;
        let deadline = Instant::now() + LOOK_FOR_CODES;
        // This device's own code, if it's showing one, isn't the one typed.
        let own = mdns
            .pairing
            .lock()
            .expect("pairing")
            .as_ref()
            .map(|(full, _)| full.clone());
        let mut addresses = Vec::new();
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
        self.pair_by_code_at(typed, &addresses)
    }

    pub(crate) fn pair_by_code_at(
        &self,
        typed: &str,
        addresses: &[SocketAddr],
    ) -> Result<Member, Error> {
        if addresses.is_empty() {
            return Err(Error::Link(
                "no device on the network is showing a code".into(),
            ));
        }
        let mut last = Error::CodeGone;
        for address in addresses {
            match self.pair_by_code_with(typed, *address) {
                Ok(member) => return Ok(member),
                Err(error) => last = error,
            }
        }
        Err(last)
    }

    fn pair_by_code_with(&self, typed: &str, address: SocketAddr) -> Result<Member, Error> {
        let mut stream = reach(address)?;
        let (typing, first) = self.inner.device().type_code(typed)?;
        write_frame(&mut stream, &first)?;
        let reply = read_frame(&mut stream)?;
        let (scanning, first) = self.inner.device().finish_typing(typing, &reply)?;
        write_frame(&mut stream, &first)?;
        let reply = read_frame(&mut stream)?;
        let paired = self.inner.device().finish_scan(scanning, &reply)?;
        Ok(self.inner.paired_at(paired, address))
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

    /// Member `id` was found at `address`: open a session unless one's open.
    /// DNS-SD calls this as it finds members.
    pub fn found(&self, id: DeviceId, address: SocketAddr) {
        self.inner.found(id, address);
    }
}

impl Drop for Network {
    fn drop(&mut self) {
        self.inner.stopped.store(true, Ordering::Relaxed);
        for peer in self.inner.peers.lock().expect("peers").values() {
            let _ = peer.stream.shutdown(std::net::Shutdown::Both);
        }
        if let Some(mdns) = &self.inner.mdns {
            let _ = mdns.daemon.shutdown();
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

    /// A pairing this device reached the other at `address` for: as
    /// [`Self::paired`], and a session opened there at once, rather than
    /// waiting for DNS-SD to find it.
    fn paired_at(self: &Arc<Self>, paired: Paired, address: SocketAddr) -> Member {
        let member = self.paired(paired);
        self.found(member.id(), address);
        member
    }

    /// Announce this device as a member under its current beacon, or stop
    /// when it's in no group.
    fn announce(&self) {
        let Some(mdns) = &self.mdns else { return };
        let beacon = self.device().beacon(now());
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

    /// Open a session with `id` where it was last found, off this thread.
    fn reach(self: &Arc<Self>, id: DeviceId) {
        let Some(address) = self.found.lock().expect("found").get(&id).copied() else {
            return;
        };
        let weak = Arc::downgrade(self);
        spawn("AriDevicesReach", weak, move |weak| {
            let Some(inner) = weak.upgrade() else { return };
            if let Err(error) = inner.connect(id, address) {
                inner
                    .host
                    .log(&format!("couldn't reach {id} at {address}: {error}"));
            }
        });
    }

    fn connect(self: &Arc<Self>, id: DeviceId, address: SocketAddr) -> Result<(), Error> {
        let mut stream = reach(address)?;
        let (connecting, first) = self.device().connect(id)?;
        write_frame(&mut stream, &first)?;
        let reply = read_frame(&mut stream)?;
        let session = connecting.finish(&reply)?;
        self.open(stream, session)
    }

    /// A session opened: send it everything held, and what was waiting, then
    /// read what the other member sends.
    fn open(self: &Arc<Self>, stream: TcpStream, session: Session) -> Result<(), Error> {
        stream.set_read_timeout(None).map_err(link)?;
        let id = session.peer();
        let reader = stream.try_clone().map_err(link)?;
        let peer = Arc::new(Peer {
            stream,
            session: Mutex::new(session),
        });
        self.peers.lock().expect("peers").insert(id, peer.clone());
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
        let weak = Arc::downgrade(self);
        spawn("AriDevicesPeer", weak, move |weak| {
            read_peer(weak, id, peer, reader)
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

    fn receive(&self, from: DeviceId, message: Message) {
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
                let _ = peer.stream.shutdown(std::net::Shutdown::Both);
            }
        }
    }

    /// Answer a device that reached this one: a pairing, or a member's
    /// session. A typed short code is followed by its pairing on the same
    /// connection.
    fn serve(self: &Arc<Self>, mut stream: TcpStream) -> Result<(), Error> {
        stream.set_nonblocking(false).map_err(link)?;
        stream
            .set_read_timeout(Some(HANDSHAKE_TIMEOUT))
            .map_err(link)?;
        loop {
            let first = read_frame(&mut stream)?;
            let answer = self.device().answer(&first, now())?;
            match answer {
                Answer::Code { reply } => write_frame(&mut stream, &reply)?,
                Answer::Paired { paired, reply } => {
                    write_frame(&mut stream, &reply)?;
                    self.end_code();
                    self.paired(paired);
                    return Ok(());
                }
                Answer::Refused { reply } => return write_frame(&mut stream, &reply),
                Answer::Session { session, reply } => {
                    write_frame(&mut stream, &reply)?;
                    return self.open(stream, session);
                }
            }
        }
    }

    /// Stop announcing a short code: it's been used, or it's run out.
    fn end_code(&self) {
        let Some(mdns) = &self.mdns else { return };
        if let Some((full, _)) = mdns.pairing.lock().expect("pairing").take() {
            let _ = mdns.daemon.unregister(&full);
        }
    }
}

impl Peer {
    /// Seal and write under one lock: frames have to arrive in the order
    /// they were sealed, and two threads sending at once would interleave.
    fn send(&self, message: &Message) -> Result<(), Error> {
        let mut session = self.session.lock().expect("session");
        let frame = session.seal(message)?;
        write_frame(&mut &self.stream, &frame)
    }
}

fn listen(weak: Weak<Inner>, listener: TcpListener) {
    while let Some(inner) = weak
        .upgrade()
        .filter(|i| !i.stopped.load(Ordering::Relaxed))
    {
        match listener.accept() {
            Ok((stream, from)) => {
                spawn("AriDevicesServe", Arc::downgrade(&inner), move |weak| {
                    let Some(inner) = weak.upgrade() else { return };
                    if let Err(error) = inner.serve(stream) {
                        inner
                            .host
                            .log(&format!("a device at {from} wasn't let in: {error}"));
                    }
                });
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                drop(inner);
                thread::sleep(Duration::from_millis(200));
            }
            Err(error) => {
                inner.host.log(&format!("the listener failed: {error}"));
                return;
            }
        }
    }
}

fn read_peer(weak: Weak<Inner>, id: DeviceId, peer: Arc<Peer>, mut reader: TcpStream) {
    loop {
        let message = read_frame(&mut reader)
            .and_then(|frame| peer.session.lock().expect("session").open(&frame));
        let Some(inner) = weak.upgrade() else { return };
        match message {
            Ok(message) => inner.receive(id, message),
            Err(_) => {
                let mut peers = inner.peers.lock().expect("peers");
                if peers.get(&id).is_some_and(|p| Arc::ptr_eq(p, &peer)) {
                    peers.remove(&id);
                }
                return;
            }
        }
    }
}

fn find(weak: Weak<Inner>, members: mdns_sd::Receiver<ServiceEvent>) {
    while let Ok(event) = members.recv() {
        let Some(inner) = weak.upgrade() else { return };
        let ServiceEvent::ServiceResolved(service) = event else {
            continue;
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

/// Renew the announcement when the beacon changes, end a short code that's
/// run out, and try the members out of touch again.
fn tick(weak: Weak<Inner>) {
    loop {
        thread::sleep(TICK);
        let Some(inner) = weak
            .upgrade()
            .filter(|i| !i.stopped.load(Ordering::Relaxed))
        else {
            return;
        };
        inner.announce();
        if let Some(mdns) = &inner.mdns {
            let ended = mdns
                .pairing
                .lock()
                .expect("pairing")
                .as_ref()
                .is_some_and(|(_, until)| now() > *until);
            if ended {
                inner.end_code();
            }
        }
        let paired: Vec<DeviceId> = inner.device().paired().iter().map(|m| m.id()).collect();
        let out_of_touch: Vec<DeviceId> = {
            let peers = inner.peers.lock().expect("peers");
            paired
                .into_iter()
                .filter(|id| !peers.contains_key(id))
                .collect()
        };
        for id in out_of_touch {
            inner.reach(id);
        }
    }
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
    stream
        .set_read_timeout(Some(HANDSHAKE_TIMEOUT))
        .map_err(link)?;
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
    if_addrs::get_if_addrs()
        .unwrap_or_default()
        .into_iter()
        .filter(|interface| !interface.is_loopback())
        .filter_map(|interface| match interface.addr {
            if_addrs::IfAddr::V4(v4) => Some(SocketAddr::new(IpAddr::V4(v4.ip), port)),
            if_addrs::IfAddr::V6(_) => None,
        })
        .collect()
}

fn write_frame(stream: &mut impl Write, frame: &[u8]) -> Result<(), Error> {
    let length = u16::try_from(frame.len()).map_err(|_| Error::TooLarge)?;
    stream.write_all(&length.to_be_bytes()).map_err(link)?;
    stream.write_all(frame).map_err(link)?;
    stream.flush().map_err(link)
}

fn read_frame(stream: &mut impl Read) -> Result<Vec<u8>, Error> {
    let mut length = [0; 2];
    stream.read_exact(&mut length).map_err(link)?;
    let mut frame = vec![0; u16::from_be_bytes(length).into()];
    stream.read_exact(&mut frame).map_err(link)?;
    Ok(frame)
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
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use crate::Kind;

    #[derive(Default)]
    struct Recorder {
        kept: Mutex<Option<String>>,
        changes: AtomicUsize,
    }

    impl Host for Recorder {
        fn keep(&self, state: &str) {
            *self.kept.lock().unwrap() = Some(state.into());
        }

        fn changed(&self) {
            self.changes.fetch_add(1, Ordering::Relaxed);
        }

        fn log(&self, _: &str) {}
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
        let kept = laptop_host.kept.lock().unwrap().clone().unwrap();
        assert_eq!(Device::restore(&kept).unwrap().paired()[0].name, "Pixel");
        assert!(phone_host.kept.lock().unwrap().is_some());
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
}
