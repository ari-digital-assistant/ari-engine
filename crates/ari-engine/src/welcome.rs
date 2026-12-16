//! What an empty conversation shows. Ari is bare until a skill other than an
//! assistant is installed, and then it greets the user, by name once a
//! remembered fact gives it, and suggests what to ask from the installed
//! skills' own examples. Frontends gather the skills and facts, word it in
//! their language, and draw it.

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
    /// A skill's own example, said as it's written.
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
/// being the assistant registry's ids, `facts` remembered, at `hour`.
pub fn welcome(skills: &[Skill], assistants: &[String], facts: &[String], hour: u8) -> Welcome {
    let name = user_name(facts);
    Welcome {
        face: face(skills, assistants),
        suggestions: suggestions(skills, name.is_none(), MAX_SUGGESTIONS),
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

/// Each skill's first example that has nothing to fill in, after a way to
/// give the name when Ari has none, up to `max`. Examples with slots, such as
/// "set a timer for {minutes} minutes", can't be sent as they're written.
fn suggestions(skills: &[Skill], ask_name: bool, max: usize) -> Vec<Suggestion> {
    ask_name
        .then_some(Suggestion::RememberName)
        .into_iter()
        .chain(
            skills
                .iter()
                .filter_map(|skill| skill.examples.iter().find(|e| !e.contains('{')))
                .map(|example| Suggestion::Example(example.clone())),
        )
        .take(max)
        .collect()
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
        }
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
        assert_eq!(
            suggestions(&skills, false, 4),
            vec![
                Suggestion::Example("what's the weather?".into()),
                Suggestion::Example("set a reminder".into())
            ]
        );
        let skills = [skill("a", &["a"]), skill("b", &["b"]), skill("c", &["c"])];
        assert_eq!(
            suggestions(&skills, true, 2),
            vec![Suggestion::RememberName, Suggestion::Example("a".into())]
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
            suggestions(&skills, false, 4),
            vec![Suggestion::Example("what timers do i have".into())]
        );
    }

    #[test]
    fn giving_the_name_comes_first_until_ari_knows_it() {
        let skills = [skill("reminder", &["set a reminder"])];
        let unknown = welcome(&skills, &assistants(), &[], 9);
        assert_eq!(unknown.suggestions[0], Suggestion::RememberName);
        let known = welcome(&skills, &assistants(), &facts(&["my name is Keith"]), 9);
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
