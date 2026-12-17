//! What an empty conversation shows. Ari is bare until a skill other than an
//! assistant is installed, and then it greets the user, by name once a
//! remembered fact gives it, and suggests what to ask from the installed
//! skills' own phrases, a different few each time. Frontends gather the
//! skills and facts, word it in their language, and draw it.

use std::sync::LazyLock;

use regex::Regex;

/// The most suggestions an empty conversation offers.
pub const MAX_SUGGESTIONS: usize = 4;

/// Only phrasings that reliably name the user. "I am" and "I'm" were dropped:
/// they catch "I am hungry". "Call me" stays, though "call me later" slips
/// through.
static NAME_PATTERNS: LazyLock<[Regex; 2]> = LazyLock::new(|| {
    [
        r"(?i)(?:the user'?s name is|my name is|call me)\s+(\p{L}[\p{L}\-']{1,30})",
        r"(?i)(?:mi chiamo|il mio nome è|chiamami)\s+(\p{L}[\p{L}\-']{1,30})",
    ]
    .map(|pattern| Regex::new(pattern).expect("the name patterns compile"))
});

/// An installed skill, as the empty conversation sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Skill {
    pub id: String,
    /// The examples its manifest gives, in its order.
    pub examples: Vec<String>,
    /// The phrase its manifest offers an empty conversation, if any.
    pub starter: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Face {
    /// No skills, or only assistants: say Ari is bare and offer the skills.
    Bare,
    /// A greeting, and suggestions to try.
    Ready,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DayPart {
    Morning,
    Afternoon,
    Evening,
}

impl DayPart {
    /// The part of the day at `hour`, from 0 to 23.
    pub fn at(hour: u8) -> Self {
        match hour {
            0..=11 => DayPart::Morning,
            12..=17 => DayPart::Afternoon,
            _ => DayPart::Evening,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Suggestion {
    /// Offered while Ari doesn't know the user's name; the frontend words it.
    RememberName,
    /// A skill's own phrase, said as it's written.
    Example(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Welcome {
    pub face: Face,
    /// The user's name, for the greeting.
    pub name: Option<String>,
    pub day_part: DayPart,
    pub suggestions: Vec<Suggestion>,
}

/// What an empty conversation shows with `skills` installed, `assistants`
/// being the assistant registry's ids, `facts` remembered, at `hour`. `seed`
/// picks which skills are suggested when there are more than fit: pass a new
/// random one each time the empty conversation shows.
pub fn welcome(
    skills: &[Skill],
    assistants: &[String],
    facts: &[String],
    hour: u8,
    seed: u64,
) -> Welcome {
    let name = user_name(facts);
    Welcome {
        face: face(skills, assistants),
        suggestions: suggestions(skills, name.is_none(), MAX_SUGGESTIONS, seed),
        name,
        day_part: DayPart::at(hour),
    }
}

/// The user's name, from the first remembered fact that gives it, as written.
pub fn user_name(facts: &[String]) -> Option<String> {
    facts.iter().find_map(|fact| {
        NAME_PATTERNS
            .iter()
            .find_map(|pattern| pattern.captures(fact))
            .map(|found| found[1].to_string())
    })
}

/// Assistants don't count: they answer questions, which Ari does without
/// them, so with nothing else installed it's still bare.
fn face(skills: &[Skill], assistants: &[String]) -> Face {
    if skills.iter().any(|skill| !assistants.contains(&skill.id)) {
        Face::Ready
    } else {
        Face::Bare
    }
}

/// One phrase from each skill, in an order shuffled by `seed`, after a way to
/// give the name when Ari has none, up to `max`.
fn suggestions(skills: &[Skill], ask_name: bool, max: usize, seed: u64) -> Vec<Suggestion> {
    let mut phrases: Vec<&String> = skills.iter().filter_map(phrase).collect();
    shuffle(&mut phrases, seed);
    ask_name
        .then_some(Suggestion::RememberName)
        .into_iter()
        .chain(phrases.into_iter().map(|p| Suggestion::Example(p.clone())))
        .take(max)
        .collect()
}

/// The skill's starter, or else its first example with nothing to fill in.
/// Examples with slots, such as "set a timer for {minutes} minutes", can't be
/// sent as they're written.
fn phrase(skill: &Skill) -> Option<&String> {
    skill
        .starter
        .as_ref()
        .or_else(|| skill.examples.iter().find(|e| !e.contains('{')))
}

/// Fisher-Yates, driven by splitmix64: the same seed always gives the same
/// order, which keeps the tests steady.
fn shuffle<T>(items: &mut [T], seed: u64) {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    for i in (1..items.len()).rev() {
        let j = (next() % (i as u64 + 1)) as usize;
        items.swap(i, j);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts(facts: &[&str]) -> Vec<String> {
        facts.iter().map(|f| f.to_string()).collect()
    }

    fn skill(id: &str, examples: &[&str]) -> Skill {
        Skill {
            id: id.to_string(),
            examples: examples.iter().map(|e| e.to_string()).collect(),
            starter: None,
        }
    }

    fn with_starter(id: &str, starter: &str, examples: &[&str]) -> Skill {
        Skill {
            starter: Some(starter.to_string()),
            ..skill(id, examples)
        }
    }

    fn texts(suggestions: &[Suggestion]) -> Vec<&str> {
        suggestions
            .iter()
            .filter_map(|s| match s {
                Suggestion::Example(text) => Some(text.as_str()),
                Suggestion::RememberName => None,
            })
            .collect()
    }

    fn assistants() -> Vec<String> {
        [
            "dev.heyari.assistant.local",
            "dev.heyari.assistant.chatgpt",
            "dev.heyari.assistant.claude",
            "dev.heyari.assistant.gemini",
        ]
        .map(String::from)
        .to_vec()
    }

    #[test]
    fn the_name_comes_from_the_fact_that_gives_it() {
        assert_eq!(
            user_name(&facts(&["i like pasta", "my name is Keith"])).as_deref(),
            Some("Keith")
        );
        assert_eq!(
            user_name(&facts(&["the user's name is Keith"])).as_deref(),
            Some("Keith")
        );
        assert_eq!(user_name(&facts(&["call me Kez"])).as_deref(), Some("Kez"));
    }

    #[test]
    fn italian_phrasings_give_the_name() {
        assert_eq!(
            user_name(&facts(&["mi chiamo Giovanni"])).as_deref(),
            Some("Giovanni")
        );
        assert_eq!(
            user_name(&facts(&["il mio nome è Anna"])).as_deref(),
            Some("Anna")
        );
        assert_eq!(
            user_name(&facts(&["chiamami Luca"])).as_deref(),
            Some("Luca")
        );
        assert_eq!(user_name(&facts(&["mi piace la pizza"])), None);
    }

    #[test]
    fn saying_how_you_are_is_not_a_name() {
        assert_eq!(user_name(&facts(&["i am hungry"])), None);
        assert_eq!(user_name(&facts(&["i'm tired"])), None);
        assert_eq!(user_name(&facts(&["i like pasta", "i work at ICE"])), None);
        assert_eq!(user_name(&[]), None);
    }

    #[test]
    fn the_day_splits_at_noon_and_six() {
        assert_eq!(DayPart::at(9), DayPart::Morning);
        assert_eq!(DayPart::at(14), DayPart::Afternoon);
        assert_eq!(DayPart::at(21), DayPart::Evening);
    }

    #[test]
    fn each_skill_offers_its_first_example_up_to_the_most() {
        let skills = [
            skill("weather", &["what's the weather?", "weather in tokyo"]),
            skill("reminder", &["set a reminder"]),
        ];
        let suggested = suggestions(&skills, false, 4, 7);
        let mut offered = texts(&suggested);
        offered.sort();
        assert_eq!(offered, vec!["set a reminder", "what's the weather?"]);
        let skills = [skill("a", &["a"]), skill("b", &["b"]), skill("c", &["c"])];
        let offered = suggestions(&skills, true, 2, 7);
        assert_eq!(offered.len(), 2);
        assert_eq!(offered[0], Suggestion::RememberName);
    }

    #[test]
    fn a_skills_starter_comes_before_its_examples() {
        let skills = [with_starter(
            "timer",
            "set a timer for 5 minutes",
            &["what timers do i have"],
        )];
        assert_eq!(
            texts(&suggestions(&skills, false, 4, 1)),
            vec!["set a timer for 5 minutes"]
        );
    }

    #[test]
    fn every_skill_gets_its_turn_when_more_than_fit() {
        let skills: Vec<Skill> = (0..8)
            .map(|i| skill(&format!("s{i}"), &[&format!("phrase {i}")]))
            .collect();
        let mut seen = std::collections::HashSet::new();
        for seed in 0..50 {
            let offered = suggestions(&skills, true, MAX_SUGGESTIONS, seed);
            assert_eq!(offered.len(), MAX_SUGGESTIONS);
            assert_eq!(offered[0], Suggestion::RememberName);
            let picked = texts(&offered);
            let unique: std::collections::HashSet<_> = picked.iter().collect();
            assert_eq!(unique.len(), picked.len(), "a skill is offered once");
            seen.extend(picked.into_iter().map(String::from));
        }
        assert_eq!(seen.len(), skills.len(), "every skill shows up over time");
    }

    #[test]
    fn the_same_seed_gives_the_same_suggestions() {
        let skills: Vec<Skill> = (0..8)
            .map(|i| skill(&format!("s{i}"), &[&format!("phrase {i}")]))
            .collect();
        assert_eq!(
            suggestions(&skills, false, 4, 42),
            suggestions(&skills, false, 4, 42)
        );
    }

    #[test]
    fn an_example_with_slots_to_fill_is_passed_over() {
        let skills = [
            skill(
                "timer",
                &["set a timer for {minutes} minutes", "what timers do i have"],
            ),
            skill("reminder", &["remind me to {text} {when}"]),
        ];
        assert_eq!(
            suggestions(&skills, false, 4, 3),
            vec![Suggestion::Example("what timers do i have".into())]
        );
    }

    #[test]
    fn giving_the_name_comes_first_until_ari_knows_it() {
        let skills = [skill("reminder", &["set a reminder"])];
        let unknown = welcome(&skills, &assistants(), &[], 9, 5);
        assert_eq!(unknown.suggestions[0], Suggestion::RememberName);
        let known = welcome(&skills, &assistants(), &facts(&["my name is Keith"]), 9, 5);
        assert_eq!(known.name.as_deref(), Some("Keith"));
        assert_eq!(
            known.suggestions,
            vec![Suggestion::Example("set a reminder".into())]
        );
    }

    #[test]
    fn ari_is_bare_until_a_skill_other_than_an_assistant_is_installed() {
        assert_eq!(face(&[], &assistants()), Face::Bare);
        let only_assistants = [
            skill("dev.heyari.assistant.chatgpt", &[]),
            skill("dev.heyari.assistant.claude", &[]),
        ];
        assert_eq!(face(&only_assistants, &assistants()), Face::Bare);
        assert_eq!(
            face(&[skill("dev.heyari.timer", &[])], &assistants()),
            Face::Ready
        );
        let mixed = [
            skill("dev.heyari.assistant.chatgpt", &[]),
            skill("dev.heyari.weather", &[]),
        ];
        assert_eq!(face(&mixed, &assistants()), Face::Ready);
    }
}
