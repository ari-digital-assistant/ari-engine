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
use crate::contacts::{ContactsError, Person};
use crate::device::INVITE_MS;
use crate::handoff::{Exchange, HandoffError};
use crate::link::{Incoming, Link, Wire};
use crate::sending::{Draft, DraftOutcome, SendError};
use crate::standby::{self, Due, Item, ItemKind, Moved, Ringer};
use crate::vote::{Ballot, Claim, Claims};
use crate::{
    Answer, Device, DeviceId, Error, Invite, Kind, Member, Message, Outgoing, Paired, Session,
};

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
/// How long a phone gets to look someone up: the user is waiting on it, and
/// a phone with an older Ari never answers.
const PEOPLE_WAIT: Duration = Duration::from_secs(5);
/// How long a phone gets to send a message: it waits up to 5 seconds itself
/// to hear whether the network took a text.
const SEND_WAIT: Duration = Duration::from_secs(15);
/// How long a phone waits for its computer to answer a check, and a computer
/// for its phone to take over an item it asked it to ring.
const STANDBY_WAIT: Duration = Duration::from_secs(10);
/// How long a computer about to sleep waits for its phones to take over.
const AWAY_WAIT: Duration = Duration::from_secs(3);
/// How long before an item is due a phone checks that its computer is
/// there, and the computer listens for the phone over Bluetooth.
const AHEAD_MS: i64 = 60_000;
/// How long a phone waits, after losing touch with a computer, before taking
/// over: a session moving between Bluetooth and the network can end a
/// moment before the next one opens.
const LOST_GRACE: Duration = if cfg!(test) {
    Duration::from_millis(300)
} else {
    Duration::from_secs(15)
};
/// An item decided this long after it was due came while the computer was
/// asleep or stalled: a phone holding it has taken it over or will now, so
/// someone at the computer or the phone being near doesn't keep it there.
const LATE_MS: i64 = 5_000;
/// A phone heard over Bluetooth this recently is near.
const NEAR: Duration = Duration::from_secs(90);
/// How long a computer listens for its phone, when one is due and it hasn't
/// heard it lately.
const LISTEN_FOR_NEAR: Duration = if cfg!(test) {
    Duration::from_millis(300)
} else {
    Duration::from_secs(5)
};
/// How long after it was due an item on standby is forgotten.
const FORGET_MS: i64 = 10 * 60_000;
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
    /// On a phone, computer `from` asks for `draft` to be sent: send it, or
    /// leave it ready for the user to. What came of it, which the computer
    /// says to the user.
    fn send_draft(&self, _from: &Member, _draft: &Draft) -> DraftOutcome {
        DraftOutcome::Failed
    }
    /// This phone holds alarms and timers on standby: wake by `at`, in
    /// milliseconds since 1970, and call [`Network::check_standby`]. None
    /// when there's nothing to wake for.
    fn standby_wake(&self, _at: Option<i64>) {}
    /// Computer `from` went away, or asked: these alarms and timers are this
    /// phone's now. Show each one's envelope as if a skill had sent it. The
    /// computer hears it once this returns.
    fn take_over(&self, _from: &Member, _items: &[Item]) {}
    /// Phone `by` took these items over from this computer.
    fn taken(&self, _by: &Member, _ids: &[String]) {}
    /// The other side cancelled a timer that moved: press card `id`'s Cancel
    /// here, quietly.
    fn cancel_card(&self, _id: &str) {}
    /// Whether this device has a Bluetooth radio, so whether not hearing a
    /// phone there means it's away.
    fn bluetooth_available(&self) -> bool {
        false
    }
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
    /// Every session's link while it's open, a replaced one too: two
    /// sessions opened at once can leave each member using a different one,
    /// so stopping closes them all.
    links: Mutex<Vec<Weak<dyn Wire>>>,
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
    /// Handoffs members haven't yet said they have.
    handoffs: Asked<()>,
    /// Where a conversation handed to this device goes before the host shows
    /// it: the engine, to follow up on.
    adopt: Mutex<Option<Adopt>>,
    /// Phones asked who they know.
    questions: Asked<Option<Vec<Person>>>,
    /// On a phone: its address book.
    find: Mutex<Option<Find>>,
    /// Phones asked to send a message.
    drafts: Asked<DraftOutcome>,
    /// On a computer: its alarms and timers on standby, as last listed. None
    /// until it lists them, so a phone isn't told at startup that there are
    /// none.
    listed: Mutex<Option<Vec<Item>>>,
    /// On a computer: what it told its phones to take over as it went to
    /// sleep, until a phone says it took them or still holds them. Its word
    /// can be lost as the network goes down, and the phone has them anyway.
    handed: Mutex<HashSet<String>>,
    /// Answers waited for: a computer's to a phone's check, a phone's to a
    /// ring or to the computer going away.
    awaiting: Mutex<HashMap<Reply, Sender<()>>>,
    /// On a phone: the computers being checked with now, one check at a
    /// time, and the items whose computer answered, so the phone isn't woken
    /// for them again.
    checking: Mutex<HashSet<DeviceId>>,
    checked: Mutex<HashSet<String>>,
    /// Where an item taken over goes before the host shows it: the engine,
    /// whose own skill may take it over.
    take: Mutex<Option<Take>>,
    /// Whether a computer is listening for its phones over Bluetooth because
    /// something they hold is due soon.
    ahead: AtomicBool,
    /// The reasons multicast is needed now; the host hears when there come
    /// to be some, and when there are none left.
    listening: Mutex<u32>,
    mdns: Option<Mdns>,
    bluetooth: Bluetooth,
    stopped: AtomicBool,
    listener: Mutex<Option<JoinHandle<()>>>,
}

type Adopt = Arc<dyn Fn(&[Exchange]) + Send + Sync>;
type Take = Arc<dyn Fn(&Item) -> Option<String> + Send + Sync>;
type Find = Arc<dyn Fn(&str) -> Option<Vec<Person>> + Send + Sync>;

/// An answer waited for, about alarms and timers on standby.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Reply {
    Check(DeviceId),
    Ring(String),
    Away(DeviceId),
}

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
    /// The Bluetooth device each member was last heard as, and when.
    heard: Mutex<HashMap<DeviceId, String>>,
    heard_at: Mutex<HashMap<DeviceId, Instant>>,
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
            links: Mutex::default(),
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
            handoffs: Asked::default(),
            adopt: Mutex::default(),
            questions: Asked::default(),
            find: Mutex::default(),
            drafts: Asked::default(),
            listed: Mutex::default(),
            handed: Mutex::default(),
            awaiting: Mutex::default(),
            checking: Mutex::default(),
            checked: Mutex::default(),
            take: Mutex::default(),
            ahead: AtomicBool::new(false),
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
        // A phone restarted holding alarms on standby wakes for them again.
        inner.standby_wake();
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

    /// On a computer: the people in `phone`'s address book who go by `name`.
    /// Blocks until the phone answers, up to [`PEOPLE_WAIT`].
    pub fn find_people(&self, phone: DeviceId, name: &str) -> Result<Vec<Person>, ContactsError> {
        self.inner.find_people(phone, name, PEOPLE_WAIT)
    }

    /// On a phone: answer a computer asking who goes by a name with `find`,
    /// None when Ari may not read the address book.
    pub fn on_find_people(
        &self,
        find: impl Fn(&str) -> Option<Vec<Person>> + Send + Sync + 'static,
    ) {
        *self.inner.find.lock().expect("find") = Some(Arc::new(find));
    }

    /// On a computer: have `phone` send `draft`. Blocks until the phone says
    /// what came of it, up to [`SEND_WAIT`].
    pub fn send_draft(&self, phone: DeviceId, draft: Draft) -> Result<DraftOutcome, SendError> {
        self.inner.send_draft(phone, draft, SEND_WAIT)
    }

    /// On a computer: its alarms and timers to keep on standby on its
    /// phones, replacing the last list. Sent to the phones in touch now, and
    /// to each as its session opens.
    pub fn set_standby(&self, items: Vec<Item>) {
        self.inner.set_standby(items);
    }

    /// On a computer: item `id` is due. Where it rings: here, or on the
    /// phone holding it, asked to if they're in touch. `in_use`: whether
    /// someone is using this computer. Blocks while it listens for the phone
    /// and asks it, up to [`LISTEN_FOR_NEAR`] and [`STANDBY_WAIT`].
    pub fn due(&self, id: &str, in_use: bool) -> Due {
        self.inner.due(id, in_use)
    }

    /// On a computer about to sleep: its phones take over what they hold.
    /// Blocks until they say they have, up to [`AWAY_WAIT`].
    pub fn away(&self) {
        self.inner.away();
    }

    /// On a phone, when [`Host::standby_wake`] said: check with each
    /// computer that what's due soon is still in hand there, and take over
    /// what one that doesn't answer has on standby here.
    pub fn check_standby(&self) {
        self.inner.check_standby();
    }

    /// Card `id` was cancelled here before it was due: a timer that moved is
    /// cancelled on the other side too, now or when they next meet.
    pub fn card_cancelled(&self, id: &str) {
        self.inner.card_cancelled(id);
    }

    /// Give each item this phone takes over to `take` before the host shows
    /// it: an envelope it returns (the phone's own skill taking the item
    /// over) replaces the item's.
    pub fn on_take_over(&self, take: impl Fn(&Item) -> Option<String> + Send + Sync + 'static) {
        *self.inner.take.lock().expect("take") = Some(Arc::new(take));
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
        for link in self
            .inner
            .links
            .lock()
            .expect("links")
            .iter()
            .filter_map(Weak::upgrade)
        {
            link.close();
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
        self.bluetooth
            .heard_at
            .lock()
            .expect("heard at")
            .insert(id, Instant::now());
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
        // Asked with a stale view, such as the tick's, after an attempt
        // just opened a session. Checked once this one is claimed: that
        // attempt's session is in `peers` before it stops reaching.
        if self.peers.lock().expect("peers").contains_key(&id) {
            self.reaching.lock().expect("reaching").remove(&id);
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
        {
            let mut links = self.links.lock().expect("links");
            links.retain(|link| link.strong_count() > 0);
            links.push(Arc::downgrade(&peer.link));
        }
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
        if let Some(items) = self.standby_for(id)
            && let Err(error) = peer.send(&Message::Standby { items })
        {
            self.host.log(&format!(
                "couldn't tell {id} the alarms on standby: {error}"
            ));
        }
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
                self.handoffs.answer(from, id, ());
                return;
            }
            Message::Standby { items } => {
                self.standing_by(from, items);
                return;
            }
            Message::StandingBy { ids } => {
                self.acknowledge(from, ids);
                return;
            }
            Message::Check { .. } => {
                self.answer_check(from);
                return;
            }
            Message::Ring { id } => {
                if self.is(Kind::Phone) {
                    self.take_over(from, Some(&[id]));
                }
                return;
            }
            Message::Taken { ids } => {
                self.taken(from, &ids);
                return;
            }
            Message::Away => {
                if self.is(Kind::Phone) {
                    self.take_over(from, None);
                }
                return;
            }
            Message::Cancel { id } => {
                self.cancelled(from, &id);
                return;
            }
            Message::FindPeople { id, name } => {
                if self.is(Kind::Phone) {
                    self.tell_people(from, id, &name);
                }
                return;
            }
            Message::People { id, people } => {
                self.questions.answer(from, id, people);
                return;
            }
            Message::SendDraft { id, draft } => {
                if self.is(Kind::Phone) {
                    // On a thread of its own, as a text takes seconds to go
                    // and a wake vote can't wait behind it.
                    spawn("AriDevicesSend", Arc::downgrade(self), move |weak| {
                        if let Some(inner) = weak.upgrade() {
                            inner.send_for(from, id, &draft);
                        }
                    });
                }
                return;
            }
            Message::DraftOutcome { id, outcome } => {
                self.drafts.answer(from, id, outcome);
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
        self.handoffs
            .ask(to, wait, |id| send_handoff(&peer, id, exchanges))?
            .ok_or(HandoffError::NoAnswer)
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

    fn find_people(
        &self,
        phone: DeviceId,
        name: &str,
        wait: Duration,
    ) -> Result<Vec<Person>, ContactsError> {
        let peer = self.peer(phone).ok_or(ContactsError::NotInTouch)?;
        let name = name.to_string();
        self.questions
            .ask(phone, wait, |id| {
                peer.send(&Message::FindPeople { id, name })
            })
            .map_err(|_| ContactsError::NotInTouch)?
            .ok_or(ContactsError::NoAnswer)?
            .ok_or(ContactsError::NotAllowed)
    }

    /// Computer `from` asked who goes by `name`. Unanswered until the engine
    /// is up, which has the address book.
    fn tell_people(&self, from: DeviceId, id: u64, name: &str) {
        let Some(find) = self.find.lock().expect("find").clone() else {
            return;
        };
        let people = find(name);
        if let Some(Err(error)) = self
            .peer(from)
            .map(|peer| peer.send(&Message::People { id, people }))
        {
            self.host.log(&format!(
                "couldn't tell {from} who this phone knows: {error}"
            ));
        }
    }

    fn send_draft(
        &self,
        phone: DeviceId,
        draft: Draft,
        wait: Duration,
    ) -> Result<DraftOutcome, SendError> {
        let peer = self.peer(phone).ok_or(SendError::NotInTouch)?;
        self.drafts
            .ask(phone, wait, |id| {
                peer.send(&Message::SendDraft { id, draft })
            })
            .map_err(|_| SendError::NotInTouch)?
            .ok_or(SendError::NoAnswer)
    }

    /// Computer `from` asked for `draft` to be sent.
    fn send_for(&self, from: DeviceId, id: u64, draft: &Draft) {
        let Some(member) = self.member(from) else {
            return;
        };
        let outcome = self.host.send_draft(&member, draft);
        if let Some(Err(error)) = self
            .peer(from)
            .map(|peer| peer.send(&Message::DraftOutcome { id, outcome }))
        {
            self.host.log(&format!(
                "couldn't tell {from} what came of its message: {error}"
            ));
        }
    }

    fn is(&self, kind: Kind) -> bool {
        self.device().kind() == kind
    }

    fn member(&self, id: DeviceId) -> Option<Member> {
        self.device()
            .paired()
            .into_iter()
            .find(|m| m.id() == id)
            .cloned()
    }

    /// Member `id` by name, for the log.
    fn named(&self, id: DeviceId) -> String {
        self.member(id)
            .map_or_else(|| id.to_string(), |member| member.name)
    }

    fn peer(&self, id: DeviceId) -> Option<Arc<Peer>> {
        self.peers.lock().expect("peers").get(&id).cloned()
    }

    /// The phones a session is open with.
    fn phones_in_touch(&self) -> Vec<(DeviceId, Arc<Peer>)> {
        let phones: HashSet<DeviceId> = self
            .device()
            .paired()
            .into_iter()
            .filter(|m| m.kind == Kind::Phone)
            .map(Member::id)
            .collect();
        self.peers
            .lock()
            .expect("peers")
            .iter()
            .filter(|(id, _)| phones.contains(id))
            .map(|(id, peer)| (*id, peer.clone()))
            .collect()
    }

    /// Keep the state when only the alarms on standby changed: the paired
    /// devices didn't, so the host isn't told they did.
    fn keep_standby(&self) {
        let state = self.device().keep();
        self.host.keep(&state);
    }

    /// Send `message` on `peer` and wait up to `wait` for the answer `reply`.
    fn ask(&self, reply: Reply, peer: &Peer, message: &Message, wait: Duration) -> bool {
        let (answered, answer) = mpsc::channel();
        self.awaiting
            .lock()
            .expect("awaiting")
            .insert(reply.clone(), answered);
        let got = peer.send(message).is_ok() && answer.recv_timeout(wait).is_ok();
        self.awaiting.lock().expect("awaiting").remove(&reply);
        got
    }

    fn answered(&self, reply: &Reply) {
        if let Some(waiting) = self.awaiting.lock().expect("awaiting").remove(reply) {
            let _ = waiting.send(());
        }
    }

    /// What a computer lists on standby for member `id`, when it's a phone
    /// and the computer has listed anything.
    fn standby_for(&self, id: DeviceId) -> Option<Vec<Item>> {
        let phone = self
            .member(id)
            .is_some_and(|member| member.kind == Kind::Phone);
        if !phone || !self.is(Kind::Computer) {
            return None;
        }
        self.listed.lock().expect("listed").clone()
    }

    fn set_standby(&self, mut items: Vec<Item>) {
        // What a phone took over is its own now, not on standby there again.
        let moved: HashSet<String> = self.device().standby().moved.keys().cloned().collect();
        items.retain(|item| !moved.contains(&item.id));
        let listed: HashSet<String> = items.iter().map(|item| item.id.clone()).collect();
        let now = now();
        let dropped: Vec<Item> = self
            .listed
            .lock()
            .expect("listed")
            .replace(items.clone())
            .unwrap_or_default()
            .into_iter()
            .filter(|item| item.due > now && !listed.contains(&item.id))
            .collect();
        // A phone holding one may have taken it over already, out of touch
        // or not yet heard: it's cancelled there if it says so.
        let changed = {
            let mut device = self.device();
            let standby = device.standby();
            let before = standby.clone();
            for item in dropped {
                if standby.holder(&item.id).is_some() {
                    standby.withdrawn.insert(item.id, item.due);
                }
            }
            standby.withdrawn.retain(|id, _| !listed.contains(id));
            self.handed
                .lock()
                .expect("handed")
                .retain(|id| listed.contains(id));
            for ids in standby.acknowledged.values_mut() {
                ids.retain(|id| listed.contains(id));
            }
            standby.acknowledged.retain(|_, ids| !ids.is_empty());
            *standby != before
        };
        if changed {
            self.keep_standby();
        }
        for (id, peer) in self.phones_in_touch() {
            let message = Message::Standby {
                items: items.clone(),
            };
            if let Err(error) = peer.send(&message) {
                self.host.log(&format!(
                    "couldn't tell {id} the alarms on standby: {error}"
                ));
            }
        }
        self.listen_ahead();
    }

    /// A phone says which of this computer's items it holds.
    fn acknowledge(&self, from: DeviceId, ids: Vec<String>) {
        if !self.is(Kind::Computer) {
            return;
        }
        let listed: HashSet<String> = self
            .listed
            .lock()
            .expect("listed")
            .iter()
            .flatten()
            .map(|item| item.id.clone())
            .collect();
        let ids: Vec<String> = ids.into_iter().filter(|id| listed.contains(id)).collect();
        self.host.log(&format!(
            "{} holds {} of {} on standby",
            self.named(from),
            ids.len(),
            listed.len()
        ));
        {
            let mut handed = self.handed.lock().expect("handed");
            for id in &ids {
                handed.remove(id);
            }
        }
        {
            let mut device = self.device();
            let acknowledged = &mut device.standby().acknowledged;
            if ids.is_empty() {
                acknowledged.remove(&from);
            } else {
                acknowledged.insert(from, ids);
            }
        }
        self.keep_standby();
        self.listen_ahead();
    }

    /// A phone checks this computer is still there: the answer is the list.
    fn answer_check(&self, from: DeviceId) {
        let Some(items) = self.standby_for(from) else {
            return;
        };
        if let Some(peer) = self.peer(from)
            && let Err(error) = peer.send(&Message::Standby { items })
        {
            self.host
                .log(&format!("couldn't answer {from}'s check: {error}"));
        }
    }

    fn due(&self, id: &str, in_use: bool) -> Due {
        let (moved, holder) = {
            let mut device = self.device();
            let standby = device.standby();
            (standby.moved.contains_key(id), standby.holder(id))
        };
        if moved {
            self.host
                .log(&format!("{id} is due: it moved to the phone"));
            return Due::Moved;
        }
        if self.handed.lock().expect("handed").contains(id) {
            self.host.log(&format!(
                "{id} is due: handed to the phone as this computer went to sleep"
            ));
            return Due::Moved;
        }
        let Some(phone) = holder else {
            self.host
                .log(&format!("{id} is due: no phone holds it, ringing here"));
            return Due::Here;
        };
        let late = self
            .listed
            .lock()
            .expect("listed")
            .iter()
            .flatten()
            .find(|item| item.id == id)
            .is_some_and(|item| now() - item.due > LATE_MS);
        let in_use = in_use && !late;
        let peer = self.peer(phone);
        let near = !in_use && !late && peer.as_ref().is_some_and(|peer| self.near(phone, peer));
        let ringer = standby::ringer(peer.is_some(), near, in_use);
        self.host.log(&format!(
            "{id} is due: {} holds it; in touch {}, near {near}, in use {in_use}, late {late}: {ringer:?}",
            self.named(phone),
            peer.is_some()
        ));
        match ringer {
            Ringer::Computer => Due::Here,
            Ringer::Phone => Due::Moved,
            Ringer::AskPhone => {
                let peer = peer.expect("in touch");
                let ring = Message::Ring { id: id.into() };
                if self.ask(Reply::Ring(id.into()), &peer, &ring, STANDBY_WAIT) {
                    Due::Moved
                } else {
                    self.host.log(&format!(
                        "{} didn't take {id} in time: ringing here",
                        self.named(phone)
                    ));
                    Due::Here
                }
            }
        }
    }

    /// Whether phone `id`, in touch on `peer`, is near this computer: their
    /// session runs over Bluetooth, or it was heard there lately, listening
    /// a moment more if it wasn't. A computer without Bluetooth counts it
    /// near whenever they're in touch.
    fn near(&self, id: DeviceId, peer: &Peer) -> bool {
        if !self.host.bluetooth_available() || peer.bluetooth {
            return true;
        }
        let heard = || {
            self.bluetooth
                .heard_at
                .lock()
                .expect("heard at")
                .get(&id)
                .is_some_and(|at| at.elapsed() < NEAR)
        };
        if heard() {
            return true;
        }
        self.scan(true);
        let until = Instant::now() + LISTEN_FOR_NEAR;
        let mut near = false;
        while Instant::now() < until {
            if heard() {
                near = true;
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }
        self.scan(false);
        near
    }

    /// Listen for the phones over Bluetooth while something they hold is
    /// due within a minute, so by then the computer knows whether one is
    /// near.
    fn listen_ahead(&self) {
        let now = now();
        let held: HashSet<String> = self
            .device()
            .standby()
            .acknowledged
            .values()
            .flatten()
            .cloned()
            .collect();
        let wanted = self.host.bluetooth_available()
            && self
                .listed
                .lock()
                .expect("listed")
                .iter()
                .flatten()
                .any(|item| {
                    held.contains(&item.id)
                        && item.due <= now + AHEAD_MS
                        && item.due + AHEAD_MS >= now
                });
        if self.ahead.swap(wanted, Ordering::Relaxed) != wanted {
            self.scan(wanted);
        }
    }

    fn away(&self) {
        let (holding, held): (HashSet<DeviceId>, Vec<String>) = {
            let mut device = self.device();
            let acknowledged = &device.standby().acknowledged;
            (
                acknowledged.keys().copied().collect(),
                acknowledged.values().flatten().cloned().collect(),
            )
        };
        // A phone out of touch takes them over too, when it notices.
        self.handed.lock().expect("handed").extend(held);
        let until = Instant::now() + AWAY_WAIT;
        for (id, peer) in self.phones_in_touch() {
            if holding.contains(&id) {
                let wait = until.saturating_duration_since(Instant::now());
                self.ask(Reply::Away(id), &peer, &Message::Away, wait);
            }
        }
    }

    /// Phone `from` took these items over from this computer. One that came
    /// off standby here meanwhile is cancelled there.
    fn taken(self: &Arc<Self>, from: DeviceId, all: &[String]) {
        if !self.is(Kind::Computer) {
            return;
        }
        let listed = self.listed.lock().expect("listed").clone();
        {
            let mut handed = self.handed.lock().expect("handed");
            for id in all {
                handed.remove(id);
            }
        }
        let (withdrawn, ids): (Vec<String>, Vec<String>) = {
            let mut device = self.device();
            let withdrawn = &mut device.standby().withdrawn;
            all.iter()
                .cloned()
                .partition(|id| withdrawn.remove(id).is_some())
        };
        if !withdrawn.is_empty() {
            self.host.log(&format!(
                "{} took over {withdrawn:?}, which came off standby here: cancelling them there",
                self.named(from)
            ));
            self.send(
                withdrawn
                    .into_iter()
                    .map(|id| Outgoing {
                        to: from,
                        message: Message::Cancel { id },
                    })
                    .collect(),
            );
        }
        {
            let mut device = self.device();
            let standby = device.standby();
            let timers = listed
                .iter()
                .flatten()
                .filter(|item| item.kind == ItemKind::Timer && ids.contains(&item.id));
            for item in timers {
                let moved = Moved {
                    with: from,
                    due: item.due,
                };
                standby.moved.insert(item.id.clone(), moved);
            }
            if let Some(held) = standby.acknowledged.get_mut(&from) {
                held.retain(|id| !ids.contains(id));
            }
            standby.acknowledged.retain(|_, ids| !ids.is_empty());
        }
        self.keep_standby();
        if !ids.is_empty() {
            self.host
                .log(&format!("{} took over {ids:?}", self.named(from)));
            if let Some(member) = self.member(from) {
                self.host.taken(&member, &ids);
            }
        }
        // Only now: a computer about to sleep, or ringing one, goes on once
        // the host has it.
        for id in all {
            self.answered(&Reply::Ring(id.clone()));
        }
        self.answered(&Reply::Away(from));
    }

    /// Computer `from` listed what it has on standby on this phone. When it
    /// answers a check, what's due soon is in hand there.
    fn standing_by(&self, from: DeviceId, mut items: Vec<Item>) {
        if !self.is(Kind::Phone) {
            return;
        }
        // Listed again before the computer heard it moved: it's this
        // phone's already, not held.
        {
            let mut device = self.device();
            let moved = &device.standby().moved;
            items.retain(|item| !moved.get(&item.id).is_some_and(|moved| moved.with == from));
        }
        let ids: Vec<String> = items.iter().map(|item| item.id.clone()).collect();
        self.host.log(&format!(
            "holding {} on standby for {}",
            ids.len(),
            self.named(from)
        ));
        if self
            .awaiting
            .lock()
            .expect("awaiting")
            .contains_key(&Reply::Check(from))
        {
            let soon = now() + AHEAD_MS;
            let due_soon = items.iter().filter(|item| item.due <= soon);
            let mut checked = self.checked.lock().expect("checked");
            checked.extend(due_soon.map(|item| item.id.clone()));
        }
        let held: HashSet<String> = {
            let mut device = self.device();
            let held = &mut device.standby().held;
            if items.is_empty() {
                held.remove(&from);
            } else {
                held.insert(from, items);
            }
            held.values()
                .flatten()
                .map(|item| item.id.clone())
                .collect()
        };
        self.checked
            .lock()
            .expect("checked")
            .retain(|id| held.contains(id));
        self.keep_standby();
        self.answered(&Reply::Check(from));
        if let Some(peer) = self.peer(from)
            && let Err(error) = peer.send(&Message::StandingBy { ids })
        {
            self.host
                .log(&format!("couldn't tell {from} what's on standby: {error}"));
        }
        self.standby_wake();
    }

    /// Tell the host when this phone next checks with a computer: shortly
    /// before the soonest item held that hasn't been checked.
    fn standby_wake(&self) {
        if !self.is(Kind::Phone) {
            return;
        }
        let checked = self.checked.lock().expect("checked").clone();
        let at = self
            .device()
            .standby()
            .held
            .values()
            .flatten()
            .filter(|item| !checked.contains(&item.id))
            .map(|item| item.due - AHEAD_MS)
            .min();
        self.host.standby_wake(at);
    }

    fn check_standby(self: &Arc<Self>) {
        if !self.is(Kind::Phone) {
            return;
        }
        let soon = now() + AHEAD_MS;
        let checked = self.checked.lock().expect("checked").clone();
        let due: Vec<(DeviceId, Vec<String>)> = self
            .device()
            .standby()
            .held
            .iter()
            .map(|(computer, items)| {
                let ids = items
                    .iter()
                    .filter(|item| item.due <= soon && !checked.contains(&item.id))
                    .map(|item| item.id.clone())
                    .collect();
                (*computer, ids)
            })
            .filter(|(_, ids): &(DeviceId, Vec<String>)| !ids.is_empty())
            .collect();
        for (computer, ids) in due {
            if !self.checking.lock().expect("checking").insert(computer) {
                continue;
            }
            spawn("AriDevicesCheck", Arc::downgrade(self), move |weak| {
                let Some(inner) = weak.upgrade() else { return };
                let check = Message::Check { ids: ids.clone() };
                let answered = inner.peer(computer).is_some_and(|peer| {
                    inner.ask(Reply::Check(computer), &peer, &check, STANDBY_WAIT)
                });
                inner.checking.lock().expect("checking").remove(&computer);
                if !answered {
                    inner.take_over(computer, Some(&ids));
                }
            });
        }
    }

    /// The items computer `from` has on standby here become this phone's:
    /// those in `ids`, or else all that aren't due yet (the computer rang
    /// the rest). Each goes to the engine, then the host. A computer asking
    /// for some hears which once the host has them, so it rings them itself
    /// if this phone can't; one going away can't wait, and hears at once.
    /// Either way it hears now or when they next meet, and an item in `ids`
    /// this phone took before is counted as taken again.
    fn take_over(self: &Arc<Self>, from: DeviceId, ids: Option<&[String]>) {
        let now = now();
        let (mut taking, already) = {
            let mut device = self.device();
            let standby = device.standby();
            let held = standby.held.remove(&from).unwrap_or_default();
            let (taking, keeping): (Vec<Item>, Vec<Item>) = held
                .into_iter()
                .partition(|item| ids.map_or(item.due > now, |ids| ids.contains(&item.id)));
            if ids.is_some() && !keeping.is_empty() {
                standby.held.insert(from, keeping);
            }
            // Alarms too: the computer may have dropped one meanwhile.
            for item in &taking {
                let moved = Moved {
                    with: from,
                    due: item.due,
                };
                standby.moved.insert(item.id.clone(), moved);
            }
            let already: Vec<String> = ids
                .into_iter()
                .flatten()
                .filter(|id| !taking.iter().any(|item| &item.id == *id))
                .filter(|id| {
                    standby
                        .moved
                        .get(*id)
                        .is_some_and(|moved| moved.with == from)
                })
                .cloned()
                .collect();
            (taking, already)
        };
        self.keep_standby();
        {
            let mut checked = self.checked.lock().expect("checked");
            for item in &taking {
                checked.remove(&item.id);
            }
        }
        self.standby_wake();
        self.host.log(&format!(
            "taking over {} from {} ({})",
            taking.len(),
            self.named(from),
            ids.map_or("all not yet due".to_string(), |ids| format!("{ids:?}"))
        ));
        let taken: Vec<String> = already
            .into_iter()
            .chain(taking.iter().map(|item| item.id.clone()))
            .collect();
        let going_away = ids.is_none();
        if going_away {
            self.tell_taken(from, taken.clone());
        }
        if !taking.is_empty() {
            let take = self.take.lock().expect("take").clone();
            if let Some(take) = take {
                for item in &mut taking {
                    if let Some(envelope) = take(item) {
                        item.envelope = envelope;
                    }
                }
            }
            if let Some(member) = self.member(from) {
                self.host.take_over(&member, &taking);
            }
        }
        if !going_away {
            self.tell_taken(from, taken);
        }
    }

    /// Tell computer `from` this phone took items `ids` over.
    fn tell_taken(self: &Arc<Self>, from: DeviceId, ids: Vec<String>) {
        if ids.is_empty() {
            return;
        }
        self.send(vec![Outgoing {
            to: from,
            message: Message::Taken { ids },
        }]);
    }

    /// The session with member `id` ended. A computer with items on standby
    /// here: once it's been out of touch a moment, they're this phone's.
    fn lost(self: &Arc<Self>, id: DeviceId) {
        if !self.device().standby().held.contains_key(&id) {
            return;
        }
        spawn("AriDevicesLost", Arc::downgrade(self), move |weak| {
            thread::sleep(LOST_GRACE);
            let Some(inner) = weak.upgrade() else { return };
            if inner.peer(id).is_none() {
                inner.take_over(id, None);
            }
        });
    }

    fn card_cancelled(self: &Arc<Self>, id: &str) {
        let moved = self.device().standby().moved.remove(id);
        let Some(moved) = moved else { return };
        self.keep_standby();
        if moved.due > now() {
            self.send(vec![Outgoing {
                to: moved.with,
                message: Message::Cancel { id: id.into() },
            }]);
        }
    }

    /// Member `from` cancelled a timer that moved: cancel it here too.
    fn cancelled(&self, from: DeviceId, id: &str) {
        let removed = {
            let mut device = self.device();
            let moved = &mut device.standby().moved;
            if moved.get(id).is_some_and(|moved| moved.with == from) {
                moved.remove(id)
            } else {
                None
            }
        };
        if removed.is_some() {
            self.keep_standby();
            self.host.cancel_card(id);
        }
    }

    /// Forget alarms and timers on standby well past due.
    fn forget_past(&self) {
        let forgot = self.device().standby().prune(now() - FORGET_MS);
        if forgot {
            self.keep_standby();
            self.standby_wake();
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

/// Questions sent to members and not yet answered, by id: the member each
/// went to, and the caller waiting.
struct Asked<T> {
    waiting: Mutex<HashMap<u64, (DeviceId, Sender<T>)>>,
    next: AtomicU64,
}

impl<T> Default for Asked<T> {
    fn default() -> Self {
        Self {
            waiting: Mutex::default(),
            next: AtomicU64::new(0),
        }
    }
}

impl<T> Asked<T> {
    /// Ask `member` the question `send` sends under the id it's given, and
    /// wait up to `wait` for the answer: None when it doesn't come in time.
    fn ask<E>(
        &self,
        member: DeviceId,
        wait: Duration,
        send: impl FnOnce(u64) -> Result<(), E>,
    ) -> Result<Option<T>, E> {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let (answered, answer) = mpsc::channel();
        self.waiting
            .lock()
            .expect("waiting")
            .insert(id, (member, answered));
        let got = send(id).map(|()| answer.recv_timeout(wait).ok());
        self.waiting.lock().expect("waiting").remove(&id);
        got
    }

    /// Member `from` answered question `id`.
    fn answer(&self, from: DeviceId, id: u64, answer: T) {
        let mut waiting = self.waiting.lock().expect("waiting");
        if waiting.get(&id).is_some_and(|(asked, _)| *asked == from)
            && let Some((_, caller)) = waiting.remove(&id)
        {
            let _ = caller.send(answer);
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
                    inner.lost(id);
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
        inner.forget_past();
        let kind = inner.device().kind();
        match kind {
            Kind::Computer => inner.listen_ahead(),
            Kind::Phone => inner.check_standby(),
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
    use crate::contacts::Channel;
    use crate::vote::Outcome;

    #[derive(Default)]
    struct Recorder {
        kept: Mutex<Option<String>>,
        changes: AtomicUsize,
        /// The conversations handed to this device, and who from.
        handed: Mutex<Vec<(String, Vec<Exchange>)>>,
        /// When a phone asked to be woken for its checks.
        wake: Mutex<Option<i64>>,
        /// The items a phone took over, and who from; those a computer heard
        /// were taken, and by whom; the cards it was asked to cancel.
        took: Mutex<Vec<(String, Vec<Item>)>>,
        taken: Mutex<Vec<(String, Vec<String>)>>,
        cancelled: Mutex<Vec<String>>,
        /// The messages a phone was asked to send, and who by.
        drafts: Mutex<Vec<(String, Draft)>>,
        /// Whether it has a Bluetooth radio, which hears nothing.
        bluetooth: bool,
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

        fn send_draft(&self, from: &Member, draft: &Draft) -> DraftOutcome {
            if draft.text == "slow" {
                thread::sleep(Duration::from_millis(300));
            }
            self.drafts
                .lock()
                .unwrap()
                .push((from.name.clone(), draft.clone()));
            DraftOutcome::Ready {
                app: "WhatsApp".into(),
            }
        }

        fn standby_wake(&self, at: Option<i64>) {
            *self.wake.lock().unwrap() = at;
        }

        fn take_over(&self, from: &Member, items: &[Item]) {
            self.took
                .lock()
                .unwrap()
                .push((from.name.clone(), items.to_vec()));
        }

        fn taken(&self, by: &Member, ids: &[String]) {
            self.taken
                .lock()
                .unwrap()
                .push((by.name.clone(), ids.to_vec()));
        }

        fn cancel_card(&self, id: &str) {
            self.cancelled.lock().unwrap().push(id.into());
        }

        fn bluetooth_available(&self) -> bool {
            self.bluetooth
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
    fn reaching_a_member_already_in_touch_opens_no_second_session() {
        let ((laptop, _), (phone, _)) = in_touch();
        phone.inner.reach(id(&laptop));
        // An attempt is claimed before its thread starts, so none claimed
        // now means none started.
        assert!(!phone.inner.reaching.lock().unwrap().contains(&id(&laptop)));
    }

    #[test]
    fn a_member_stopping_closes_a_session_it_had_replaced() {
        let ((laptop, _), (phone, _)) = in_touch();
        let first = laptop.inner.peer(id(&phone)).unwrap();
        let second = reach(here(&laptop))
            .and_then(Link::tcp)
            .and_then(|link| phone.inner.connect(id(&laptop), link));
        assert!(second.is_ok());
        assert!(eventually(|| laptop
            .inner
            .peer(id(&phone))
            .is_some_and(|peer| !Arc::ptr_eq(&peer, &first))));
        // As when two sessions open at once and the members keep different
        // ones: the laptop uses the first, the phone the second.
        laptop.inner.peers.lock().unwrap().insert(id(&phone), first);
        drop(laptop);
        assert!(eventually(|| phone.connected().is_empty()));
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

    fn gail() -> Person {
        Person {
            name: "Gail Borg".into(),
            channels: vec![Channel {
                service: "sms".into(),
                id: "+35699000000".into(),
            }],
        }
    }

    #[test]
    fn a_phone_says_who_it_knows_by_the_name_a_computer_asks_for() {
        let ((laptop, _), (phone, _)) = in_touch();
        phone.on_find_people(|name| Some(if name == "gail" { vec![gail()] } else { vec![] }));
        assert_eq!(laptop.find_people(id(&phone), "gail"), Ok(vec![gail()]));
        assert_eq!(laptop.find_people(id(&phone), "mario"), Ok(vec![]));
    }

    #[test]
    fn a_phone_ari_may_not_read_the_address_book_of_says_so() {
        let ((laptop, _), (phone, _)) = in_touch();
        phone.on_find_people(|_| None);
        assert_eq!(
            laptop.find_people(id(&phone), "gail"),
            Err(ContactsError::NotAllowed)
        );
    }

    #[test]
    fn a_computer_is_never_asked_who_it_knows() {
        let ((laptop, _), (phone, _)) = in_touch();
        laptop.on_find_people(|_| Some(vec![gail()]));
        assert_eq!(
            phone
                .inner
                .find_people(id(&laptop), "gail", Duration::from_millis(200)),
            Err(ContactsError::NoAnswer)
        );
    }

    #[test]
    fn a_phone_s_late_answer_isn_t_taken_for_the_next_name_s() {
        let ((laptop, _), (phone, _)) = in_touch();
        phone.on_find_people(|name| {
            if name == "gail" {
                thread::sleep(Duration::from_millis(300));
            }
            Some(if name == "gail" { vec![gail()] } else { vec![] })
        });
        assert_eq!(
            laptop
                .inner
                .find_people(id(&phone), "gail", Duration::from_millis(100)),
            Err(ContactsError::NoAnswer)
        );
        assert_eq!(laptop.find_people(id(&phone), "mario"), Ok(vec![]));
    }

    fn draft(text: &str) -> Draft {
        Draft {
            text: text.into(),
            service: Some("whatsapp".into()),
            recipient_id: Some("35699000000".into()),
            recipient_label: Some("Gail Borg".into()),
            delivery: Some("compose".into()),
        }
    }

    #[test]
    fn a_phone_is_sent_a_computer_s_message_and_says_what_came_of_it() {
        let ((laptop, _), (phone, phone_host)) = in_touch();
        assert_eq!(
            laptop.send_draft(id(&phone), draft("On my way")),
            Ok(DraftOutcome::Ready {
                app: "WhatsApp".into()
            })
        );
        assert_eq!(
            *phone_host.drafts.lock().unwrap(),
            [("Laptop".to_string(), draft("On my way"))]
        );
    }

    #[test]
    fn a_message_for_a_phone_out_of_touch_never_leaves() {
        let ((laptop, _), (phone, phone_host)) = in_touch();
        let to = id(&phone);
        drop(phone);
        assert!(eventually(|| laptop.connected().is_empty()));
        assert_eq!(
            laptop.send_draft(to, draft("On my way")),
            Err(SendError::NotInTouch)
        );
        assert!(phone_host.drafts.lock().unwrap().is_empty());
    }

    #[test]
    fn a_phone_slow_to_send_still_hears_the_wake_vote() {
        let ((laptop, _), (phone, phone_host)) = in_touch();
        assert_eq!(
            laptop
                .inner
                .send_draft(id(&phone), draft("slow"), Duration::from_millis(50)),
            Err(SendError::NoAnswer)
        );
        laptop.set_conversation(true);
        assert!(eventually(|| !phone
            .inner
            .talking
            .lock()
            .unwrap()
            .is_empty()));
        assert!(phone_host.drafts.lock().unwrap().is_empty());
    }

    #[test]
    fn a_computer_sends_nothing_for_a_phone() {
        let ((laptop, laptop_host), (phone, _)) = in_touch();
        assert_eq!(
            phone
                .inner
                .send_draft(id(&laptop), draft("On my way"), Duration::from_millis(200)),
            Err(SendError::NoAnswer)
        );
        assert!(laptop_host.drafts.lock().unwrap().is_empty());
    }

    fn item(id: &str, kind: ItemKind, due: i64) -> Item {
        Item {
            id: id.into(),
            kind,
            title: "Pasta timer".into(),
            due,
            skill: "dev.heyari.timer".into(),
            envelope: format!(r#"{{"cards":[{{"id":"{id}"}}]}}"#),
        }
    }

    /// In touch, with the laptop's `items` on standby on the phone.
    fn standing_by(items: &[Item]) -> ((Network, Arc<Recorder>), (Network, Arc<Recorder>)) {
        let ((laptop, laptop_host), (phone, phone_host)) = in_touch();
        laptop.set_standby(items.to_vec());
        let ids: Vec<String> = items.iter().map(|item| item.id.clone()).collect();
        assert!(eventually(|| {
            let mut held = laptop.inner.device().standby().acknowledged.clone();
            held.remove(&id(&phone)).unwrap_or_default() == ids
        }));
        ((laptop, laptop_host), (phone, phone_host))
    }

    fn held(network: &Network) -> Vec<Item> {
        network
            .inner
            .device()
            .standby()
            .held
            .values()
            .flatten()
            .cloned()
            .collect()
    }

    fn moved(network: &Network) -> Vec<String> {
        let mut ids: Vec<String> = network
            .inner
            .device()
            .standby()
            .moved
            .keys()
            .cloned()
            .collect();
        ids.sort();
        ids
    }

    #[test]
    fn a_computer_s_alarms_go_on_standby_on_its_phone_which_wakes_ahead_of_them() {
        let due = now() + 600_000;
        let pasta = item("card_t_1", ItemKind::Timer, due);
        let ((_, _), (phone, phone_host)) = standing_by(std::slice::from_ref(&pasta));
        assert_eq!(held(&phone), [pasta]);
        assert_eq!(*phone_host.wake.lock().unwrap(), Some(due - AHEAD_MS));
        // Nothing moved yet.
        assert!(phone_host.took.lock().unwrap().is_empty());
    }

    #[test]
    fn a_changed_list_replaces_the_last() {
        let due = now() + 600_000;
        let ((laptop, _), (phone, phone_host)) =
            standing_by(&[item("card_t_1", ItemKind::Timer, due)]);
        laptop.set_standby(Vec::new());
        assert!(eventually(|| held(&phone).is_empty()));
        assert!(eventually(|| phone_host.wake.lock().unwrap().is_none()));
        assert!(laptop.inner.device().standby().acknowledged.is_empty());
    }

    #[test]
    fn a_computer_going_to_sleep_hands_its_phone_what_s_not_yet_due() {
        let soon = now() + 600_000;
        let items = [
            item("card_t_1", ItemKind::Timer, soon),
            item("alarm-3", ItemKind::Alarm, soon + 1),
        ];
        let ((laptop, laptop_host), (phone, phone_host)) = standing_by(&items);
        phone.on_take_over(|item| (item.kind == ItemKind::Timer).then(|| "adopted".to_string()));

        let started = Instant::now();
        laptop.away();
        assert!(started.elapsed() < AWAY_WAIT);
        // The phone tells the computer before its host has them.
        assert!(eventually(|| phone_host.took.lock().unwrap().len() == 1));
        let took = phone_host.took.lock().unwrap().clone();
        assert_eq!(took[0].0, "Laptop");
        let envelopes: Vec<&str> = took[0].1.iter().map(|i| i.envelope.as_str()).collect();
        assert_eq!(envelopes, ["adopted", items[1].envelope.as_str()]);
        assert_eq!(
            *laptop_host.taken.lock().unwrap(),
            [(
                "Pixel".to_string(),
                vec!["card_t_1".to_string(), "alarm-3".to_string()]
            )]
        );
        assert!(held(&phone).is_empty());
        // Only the timer moved for good: cancelling it on either side
        // cancels it on both. The alarm left the computer, which can still
        // cancel it on the phone if it dropped it meanwhile.
        assert_eq!(moved(&phone), ["alarm-3", "card_t_1"]);
        assert_eq!(moved(&laptop), ["card_t_1"]);
        assert_eq!(laptop.due("card_t_1", true), Due::Moved);

        // Listed again as the computer wakes, the timer stays the phone's,
        // and the phone doesn't hold the alarm it took again.
        laptop.set_standby(items.to_vec());
        assert!(eventually(|| laptop
            .inner
            .device()
            .standby()
            .acknowledged
            .is_empty()));
        assert!(held(&phone).is_empty());
    }

    #[test]
    fn a_phone_listed_what_it_already_took_doesn_t_hold_it_again() {
        // The computer listed it again before it heard the phone took it.
        let timer = item("card_t_1", ItemKind::Timer, now() + 600_000);
        let ((laptop, _), (phone, _)) = standing_by(std::slice::from_ref(&timer));
        phone.inner.take_over(id(&laptop), None);
        phone.inner.standing_by(id(&laptop), vec![timer]);
        assert!(held(&phone).is_empty());
    }

    #[test]
    fn a_computer_woken_as_one_is_due_leaves_what_it_handed_over_to_its_phone() {
        // The phone's word that it took the timer never came: the network
        // went as the laptop went to sleep.
        let ((laptop, _), (phone, _)) =
            standing_by(&[item("card_t_1", ItemKind::Timer, now() + 600_000)]);
        drop(phone);
        assert!(eventually(|| laptop.connected().is_empty()));
        laptop.away();
        // Woken as it's due, with someone at it.
        assert_eq!(laptop.due("card_t_1", true), Due::Moved);
    }

    #[test]
    fn a_phone_that_loses_touch_with_its_computer_takes_over_what_s_not_yet_due() {
        let now = now();
        let items = [
            item("card_t_rung", ItemKind::Timer, now - 1_000),
            item("card_t_2", ItemKind::Timer, now + 600_000),
        ];
        let ((laptop, _), (phone, phone_host)) = standing_by(&items);
        drop(laptop);
        assert!(eventually(|| phone_host.took.lock().unwrap().len() == 1));
        let took = phone_host.took.lock().unwrap().clone();
        assert_eq!(took[0].1, [items[1].clone()]);
        assert!(held(&phone).is_empty());
    }

    #[test]
    fn a_session_that_comes_back_at_once_moves_nothing() {
        let ((laptop, laptop_host), (phone, phone_host)) =
            standing_by(&[item("card_t_1", ItemKind::Timer, now() + 600_000)]);
        let kept = laptop_host.kept.lock().unwrap().clone().unwrap();
        drop(laptop);
        let laptop = Network::start(Device::restore(&kept).unwrap(), laptop_host, false).unwrap();
        // Found while its old session still seems open, it isn't reached.
        assert!(eventually(|| phone.connected().is_empty()));
        phone.found(id(&laptop), here(&laptop));
        assert!(eventually(|| phone.connected() == [id(&laptop)]));
        thread::sleep(LOST_GRACE * 2);
        assert!(phone_host.took.lock().unwrap().is_empty());
    }

    #[test]
    fn a_phone_checks_with_its_computer_before_one_is_due_and_leaves_it_there() {
        let due = now() + 30_000;
        let ((_laptop, _), (phone, phone_host)) =
            standing_by(&[item("card_t_1", ItemKind::Timer, due)]);
        phone.check_standby();
        // Answered: the phone isn't woken for it again, and keeps it held.
        assert!(eventually(|| phone_host.wake.lock().unwrap().is_none()));
        assert_eq!(held(&phone).len(), 1);
        assert!(phone_host.took.lock().unwrap().is_empty());
    }

    #[test]
    fn a_restarted_phone_whose_computer_is_gone_takes_over_at_its_check() {
        let due = now() + 30_000;
        let ((laptop, _), (phone, phone_host)) =
            standing_by(&[item("card_t_1", ItemKind::Timer, due)]);
        let kept = phone_host.kept.lock().unwrap().clone().unwrap();
        drop(phone);
        drop(laptop);

        let phone_host = Arc::new(Recorder::default());
        let phone =
            Network::start(Device::restore(&kept).unwrap(), phone_host.clone(), false).unwrap();
        // It asks to be woken for the timer again.
        assert_eq!(*phone_host.wake.lock().unwrap(), Some(due - AHEAD_MS));
        phone.check_standby();
        assert!(eventually(|| phone_host.took.lock().unwrap().len() == 1));
        assert!(held(&phone).is_empty());
    }

    #[test]
    fn a_due_item_rings_on_the_phone_when_the_computer_hears_it_nowhere_near() {
        let ((laptop, laptop_host), (_phone, phone_host)) = {
            let laptop_host = Arc::new(Recorder {
                bluetooth: true,
                ..Recorder::default()
            });
            let laptop = Network::start(
                Device::new("Laptop", Kind::Computer).unwrap(),
                laptop_host.clone(),
                false,
            )
            .unwrap();
            let (phone, phone_host) = network("Pixel", Kind::Phone);
            let mut invite = laptop.invite().unwrap();
            invite.addresses = vec![here(&laptop)];
            phone.pair(&invite).unwrap();
            assert!(eventually(|| laptop.connected() == [id(&phone)]));
            ((laptop, laptop_host), (phone, phone_host))
        };
        let due = now();
        laptop.set_standby(vec![
            item("card_t_1", ItemKind::Timer, due),
            item("card_t_2", ItemKind::Timer, due),
        ]);
        assert!(eventually(|| laptop
            .inner
            .device()
            .standby()
            .holder("card_t_2")
            .is_some()));

        // Someone at the laptop: it rings there.
        assert_eq!(laptop.due("card_t_1", true), Due::Here);
        // Nobody, and the phone not heard over Bluetooth: the phone rings it.
        assert_eq!(laptop.due("card_t_2", false), Due::Moved);
        let took = phone_host.took.lock().unwrap().clone();
        assert_eq!(took.len(), 1);
        assert_eq!(took[0].1[0].id, "card_t_2");
        assert_eq!(
            *laptop_host.taken.lock().unwrap(),
            [("Pixel".to_string(), vec!["card_t_2".to_string()])]
        );
    }

    #[test]
    fn a_computer_without_bluetooth_rings_what_s_due_while_its_phone_is_in_touch() {
        let ((laptop, _), (_phone, phone_host)) =
            standing_by(&[item("card_t_1", ItemKind::Timer, now())]);
        assert_eq!(laptop.due("card_t_1", false), Due::Here);
        assert!(phone_host.took.lock().unwrap().is_empty());
    }

    #[test]
    fn a_computer_deciding_late_leaves_it_to_its_phone_even_when_in_use() {
        // Due while the laptop slept: the phone rings it, not the laptop
        // someone has just woken.
        let ((laptop, _), (_phone, phone_host)) =
            standing_by(&[item("card_t_1", ItemKind::Timer, now() - 2 * LATE_MS)]);
        assert_eq!(laptop.due("card_t_1", true), Due::Moved);
        assert_eq!(phone_host.took.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_phone_asked_for_what_it_already_took_says_it_has_it() {
        // The laptop slept before it heard, and asks again as it wakes.
        let ((laptop, laptop_host), (phone, phone_host)) =
            standing_by(&[item("card_t_1", ItemKind::Timer, now() + 600_000)]);
        phone.inner.take_over(id(&laptop), None);
        assert!(eventually(|| laptop_host.taken.lock().unwrap().len() == 1));
        phone
            .inner
            .take_over(id(&laptop), Some(&["card_t_1".to_string()]));
        assert!(eventually(|| laptop_host.taken.lock().unwrap().len() == 2));
        // Shown on the phone once.
        assert_eq!(phone_host.took.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_computer_going_to_sleep_hears_before_its_phone_has_shown_what_it_took() {
        let ((laptop, laptop_host), (phone, _)) =
            standing_by(&[item("card_t_1", ItemKind::Timer, now() + 600_000)]);
        // The phone's engine is slow to take it over.
        phone.on_take_over(|_| {
            thread::sleep(AWAY_WAIT + Duration::from_secs(1));
            None
        });
        laptop.away();
        assert_eq!(laptop_host.taken.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_computer_out_of_touch_with_its_phone_leaves_what_it_holds_to_it() {
        let ((laptop, _), (phone, _)) =
            standing_by(&[item("card_t_1", ItemKind::Timer, now() + 600_000)]);
        drop(phone);
        assert!(eventually(|| laptop.connected().is_empty()));
        assert_eq!(laptop.due("card_t_1", false), Due::Moved);
        // Unless someone is using the computer.
        assert_eq!(laptop.due("card_t_1", true), Due::Here);
        // What the phone never said it held rings here.
        assert_eq!(laptop.due("card_t_9", false), Due::Here);
    }

    #[test]
    fn cancelling_a_moved_timer_on_either_side_cancels_it_on_the_other() {
        let soon = now() + 600_000;
        let ((laptop, laptop_host), (phone, phone_host)) = standing_by(&[
            item("card_t_1", ItemKind::Timer, soon),
            item("card_t_2", ItemKind::Timer, soon),
        ]);
        laptop.away();
        assert_eq!(moved(&laptop), ["card_t_1", "card_t_2"]);

        phone.card_cancelled("card_t_1");
        assert!(eventually(
            || *laptop_host.cancelled.lock().unwrap() == ["card_t_1"]
        ));
        laptop.card_cancelled("card_t_2");
        assert!(eventually(
            || *phone_host.cancelled.lock().unwrap() == ["card_t_2"]
        ));
        assert!(moved(&laptop).is_empty() && moved(&phone).is_empty());
        // A card that never moved goes nowhere.
        phone.card_cancelled("card_t_9");
        thread::sleep(Duration::from_millis(200));
        assert_eq!(*laptop_host.cancelled.lock().unwrap(), ["card_t_1"]);
    }

    #[test]
    fn what_a_computer_drops_while_its_phone_is_out_of_touch_is_cancelled_there() {
        let soon = now() + 600_000;
        let ((laptop, laptop_host), (phone, phone_host)) = standing_by(&[
            item("card_t_1", ItemKind::Timer, soon),
            item("alarm_1_1", ItemKind::Alarm, soon),
            item("card_t_2", ItemKind::Timer, soon),
        ]);
        // They lose touch. The timer and the alarm are cancelled on the
        // laptop, and the phone, not hearing, takes everything over.
        laptop.inner.peers.lock().unwrap()[&id(&phone)].link.close();
        laptop.set_standby(vec![item("card_t_2", ItemKind::Timer, soon)]);
        assert!(eventually(|| phone_host.took.lock().unwrap().len() == 1));

        phone.found(id(&laptop), here(&laptop));
        assert!(eventually(|| {
            let mut cancelled = phone_host.cancelled.lock().unwrap().clone();
            cancelled.sort();
            cancelled == ["alarm_1_1", "card_t_1"]
        }));
        // What's still wanted moved as usual.
        assert!(eventually(|| moved(&laptop) == ["card_t_2"]));
        let taken = laptop_host.taken.lock().unwrap().clone();
        assert_eq!(taken, [("Pixel".to_string(), vec!["card_t_2".to_string()])]);
        assert_eq!(moved(&phone), ["card_t_2"]);
        assert!(laptop.inner.device().standby().withdrawn.is_empty());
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
