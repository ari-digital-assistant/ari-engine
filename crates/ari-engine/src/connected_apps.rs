//! Apps on the computer that are signed in to the user's messaging services
//! and send for Ari. How Ari talks to one is the frontend's, as each system
//! does that its own way.

/// Whether a chat is with one person. Some apps can't always say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatKind {
    Person,
    Group,
    Unknown,
}

/// A conversation a connected app has open with someone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chat {
    /// What the app knows it by. It goes back to the app as it came, in a
    /// message's `chat`.
    pub id: String,
    pub title: String,
    pub kind: ChatKind,
    /// What tells it from another chat with the same title, to say aloud.
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found {
    pub chats: Vec<Chat>,
    /// Whether these are all there are by that name.
    pub complete: bool,
}

impl Found {
    /// As the skill that asked reads it.
    pub(crate) fn to_json(&self) -> String {
        let chats: Vec<serde_json::Value> = self
            .chats
            .iter()
            .map(|chat| {
                serde_json::json!({
                    "id": chat.id,
                    "title": chat.title,
                    "kind": match chat.kind {
                        ChatKind::Person => "person",
                        ChatKind::Group => "group",
                        ChatKind::Unknown => "unknown",
                    },
                    "detail": chat.detail,
                })
            })
            .collect();
        serde_json::json!({ "chats": chats, "complete": self.complete }).to_string()
    }
}

/// Why an app can't say who goes by a name, worded for the user.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refused {
    /// To say when nothing else can send the message.
    pub alone: String,
    /// To say after what became of it on a paired phone.
    pub by_phone: String,
}

/// The connected apps, as the engine asks for them, on the way to a message
/// the user asked for.
pub trait ConnectedApps: Send + Sync {
    /// Whether one of them sends messages by `service`.
    fn sends_by(&self, service: &str) -> bool;
    /// The chats on `service` that go by `name`. Blocks for up to 45 seconds.
    fn find(&self, service: &str, name: &str) -> Result<Found, Refused>;
    /// Why a message goes by phone when [`Self::find`] found nobody, as
    /// [`Refused::by_phone`].
    fn no_chat(&self) -> String;
}
