//! How a conversation's messages sit together on screen: which run on from
//! the one before as a group, and where a divider says how long ago they
//! were sent. Each frontend words the divider itself, in its own strings.

/// Messages from the same side this close together group.
const GROUP_WINDOW_MS: i64 = 60_000;
/// A gap longer than this between messages gets a divider.
const DIVIDER_GAP_MS: i64 = 5 * 60_000;

const MINUTE_MS: i64 = 60_000;
const HOUR_MS: i64 = 60 * MINUTE_MS;
const DAY_MS: i64 = 24 * HOUR_MS;

/// A message as grouping sees it: who sent it, and when.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sent {
    pub from_user: bool,
    pub at_ms: i64,
}

/// Where a message sits: whether it starts and ends its group, and whether
/// a divider goes above it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MessageRow {
    pub first_in_group: bool,
    pub last_in_group: bool,
    pub divider: bool,
}

/// Each of `messages`' rows, oldest first, as `messages` are.
pub fn rows(messages: &[Sent]) -> Vec<MessageRow> {
    let joins = |earlier: &Sent, later: &Sent| {
        earlier.from_user == later.from_user && later.at_ms - earlier.at_ms <= GROUP_WINDOW_MS
    };
    messages
        .iter()
        .enumerate()
        .map(|(i, message)| {
            let before = i.checked_sub(1).map(|b| &messages[b]);
            let after = messages.get(i + 1);
            MessageRow {
                first_in_group: before.is_none_or(|before| !joins(before, message)),
                last_in_group: after.is_none_or(|after| !joins(message, after)),
                divider: before.is_none_or(|before| message.at_ms - before.at_ms > DIVIDER_GAP_MS),
            }
        })
        .collect()
}

/// How long ago something was, as a divider says it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Elapsed {
    /// Under a minute ago.
    Now,
    Minutes(u32),
    Hours(u32),
    /// A day ago, under two.
    Yesterday,
    /// Two to six days ago.
    Days(u32),
    /// A week ago or more: the frontend shows the date, month and day.
    Date,
}

/// How long before `now_ms` the time `at_ms` was. A time ahead of now, as
/// a clock set back makes, is now.
pub fn elapsed(at_ms: i64, now_ms: i64) -> Elapsed {
    let gone = (now_ms - at_ms).max(0);
    let count = |unit: i64| (gone / unit) as u32;
    match gone {
        g if g < MINUTE_MS => Elapsed::Now,
        g if g < HOUR_MS => Elapsed::Minutes(count(MINUTE_MS)),
        g if g < DAY_MS => Elapsed::Hours(count(HOUR_MS)),
        _ => match count(DAY_MS) {
            1 => Elapsed::Yesterday,
            days if days < 7 => Elapsed::Days(days),
            _ => Elapsed::Date,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user(at_ms: i64) -> Sent {
        Sent { from_user: true, at_ms }
    }

    fn ari(at_ms: i64) -> Sent {
        Sent { from_user: false, at_ms }
    }

    fn row(first_in_group: bool, last_in_group: bool, divider: bool) -> MessageRow {
        MessageRow { first_in_group, last_in_group, divider }
    }

    #[test]
    fn nothing_said_has_no_rows() {
        assert!(rows(&[]).is_empty());
    }

    #[test]
    fn a_lone_message_starts_and_ends_its_group_under_a_divider() {
        assert_eq!(rows(&[user(0)]), [row(true, true, true)]);
    }

    #[test]
    fn the_same_side_within_a_minute_groups_up_to_the_minute_itself() {
        assert_eq!(rows(&[ari(0), ari(10_000)]), [row(true, false, true), row(false, true, false)]);
        assert_eq!(rows(&[ari(0), ari(60_000)]), [row(true, false, true), row(false, true, false)]);
        assert_eq!(rows(&[ari(0), ari(60_001)]), [row(true, true, true), row(true, true, false)]);
    }

    #[test]
    fn the_other_side_starts_a_group_of_its_own() {
        assert_eq!(rows(&[user(0), ari(1_000)]), [row(true, true, true), row(true, true, false)]);
    }

    #[test]
    fn a_gap_over_five_minutes_gets_a_divider_whoever_speaks() {
        let five = 5 * 60_000;
        assert!(!rows(&[user(0), ari(five)])[1].divider);
        assert!(rows(&[user(0), ari(five + 1)])[1].divider);
        assert!(rows(&[user(0), user(6 * 60_000)])[1].divider);
        assert!(!rows(&[user(0), user(30_000)])[1].divider);
    }

    #[test]
    fn a_divider_counts_minutes_hours_then_days_then_gives_the_date() {
        let ago = |ms| elapsed(0, ms);
        assert_eq!(ago(59_999), Elapsed::Now);
        assert_eq!(ago(MINUTE_MS), Elapsed::Minutes(1));
        assert_eq!(ago(5 * MINUTE_MS + 30_000), Elapsed::Minutes(5));
        assert_eq!(ago(HOUR_MS), Elapsed::Hours(1));
        assert_eq!(ago(23 * HOUR_MS), Elapsed::Hours(23));
        assert_eq!(ago(DAY_MS), Elapsed::Yesterday);
        assert_eq!(ago(2 * DAY_MS - 1), Elapsed::Yesterday);
        assert_eq!(ago(2 * DAY_MS), Elapsed::Days(2));
        assert_eq!(ago(7 * DAY_MS - 1), Elapsed::Days(6));
        assert_eq!(ago(7 * DAY_MS), Elapsed::Date);
    }

    #[test]
    fn a_time_ahead_of_now_is_now() {
        assert_eq!(elapsed(10_000, 0), Elapsed::Now);
    }
}
