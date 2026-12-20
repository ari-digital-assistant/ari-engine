use ari_core::{AppEntry, ExampleUtterance, FallbackTier, Response, Skill, SkillContext, Specificity};

// English + Italian trigger verbs. Same union-dictionary pattern as
// the other built-ins — words don't collide across these languages so
// a single contains-check disambiguates without a locale parameter.
const TRIGGER_WORDS: &[&str] = &[
    // English
    "open", "launch", "start", "run",
    // Italian: apri (open), avvia (start/launch), lancia (launch),
    // esegui (run)
    "apri", "avvia", "lancia", "esegui",
    // Italian imperative + clitic: "aprimi spotify" (open-me spotify),
    // "aprila"/"aprilo" (open-it). Natural spoken Italian that the bare
    // `apri` trigger misses because the clitic fuses onto the verb.
    "aprimi", "aprila", "aprilo", "avviami", "avviala", "avvialo",
];

// Router training examples. Natural raw text as a user would actually
// say it, paired with the canonical app name the router should emit.
//
// The canonical value stays English in every locale: `execute_with_args`
// hands `app_name` straight to the frontend's `launch_app` slot, which
// resolves it against installed apps' labels and package names. It feeds
// resolution, not display — so it isn't translated.
const OPEN_EXAMPLES_EN: &[ExampleUtterance] = &[
    ExampleUtterance { text: "open {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "please open {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "open {app} for me", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "could you open {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "would you open {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "can you open {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "launch {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "please launch {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "can you launch {app} for me", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "start {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.6 },
    ExampleUtterance { text: "start up {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.6 },
    ExampleUtterance { text: "run {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "fire up {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "boot up {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "open up {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "pull up {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "bring up {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "get {app} open", args: r#"{"app_name": "{app}"}"#, weight: 0.75 },
    ExampleUtterance { text: "get {app} running", args: r#"{"app_name": "{app}"}"#, weight: 0.75 },
    ExampleUtterance { text: "get {app} started", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "load {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "load up {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "put {app} on the screen", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "show {app} on the screen", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "take me into the {app} app", args: r#"{"app_name": "{app}"}"#, weight: 0.85 },
    ExampleUtterance { text: "switch over to {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "switch me to {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "jump into {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "go ahead and open {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.85 },
    ExampleUtterance { text: "let us open {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "i would like to open {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.75 },
    ExampleUtterance { text: "i want {app} open", args: r#"{"app_name": "{app}"}"#, weight: 0.75 },
    ExampleUtterance { text: "i want to use {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.6 },
    ExampleUtterance { text: "i would like to use {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.6 },
    ExampleUtterance { text: "i need the {app} app", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "i need to get into {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.6 },
    ExampleUtterance { text: "i need {app} on screen", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "let me use {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.6 },
    ExampleUtterance { text: "let me into the {app} app", args: r#"{"app_name": "{app}"}"#, weight: 0.85 },
    ExampleUtterance { text: "could you get {app} up", args: r#"{"app_name": "{app}"}"#, weight: 0.6 },
    ExampleUtterance { text: "can you bring {app} up", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "would you mind opening {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "can we open {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "where s the {app} app", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "open the app called {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "launch the app called {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "bring the {app} app to the front", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "make {app} the active app", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "switch to the {app} app", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "bring {app} to the foreground", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "get me into the {app} app", args: r#"{"app_name": "{app}"}"#, weight: 0.85 },
    ExampleUtterance { text: "i would like {app} on screen", args: r#"{"app_name": "{app}"}"#, weight: 0.85 },
    ExampleUtterance { text: "can i get {app} on screen", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "all i need is the {app} app open", args: r#"{"app_name": "{app}"}"#, weight: 0.85 },
    ExampleUtterance { text: "launch the {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "start the {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.6 },
    ExampleUtterance { text: "fire up the {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "open my {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "open the {app} app", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "can you start the {app} app", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "launch my {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "run the {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "launch the {app} app", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "start the {app} app", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "fire up the {app} app", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "show me the {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.6 },
    ExampleUtterance { text: "bring up the {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "i need {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.6 },
    ExampleUtterance { text: "where is my {app} app", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "switch to {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "i want to check {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.75 },
    ExampleUtterance { text: "boot up the {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
];

// The same 40 intents in natural Italian — same app spread and the same
// phrasing variety (apri / avvia / lancia / fai partire / esegui, article
// and "l'app X" variants, plus the no-launch-verb paraphrases), rather
// than a line-by-line translation of the English.
const OPEN_EXAMPLES_IT: &[ExampleUtterance] = &[
    ExampleUtterance { text: "apri {app}per favore", args: r#"{"app_name": "{app}"}"#, weight: 0.75 },
    ExampleUtterance { text: "mi apri {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "puoi aprirmi {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "potresti aprire {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.75 },
    ExampleUtterance { text: "aprimi subito {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "vorrei aprire {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.75 },
    ExampleUtterance { text: "vorrei che mi aprissi {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "ho bisogno che tu apra {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.85 },
    ExampleUtterance { text: "dai apri {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.75 },
    ExampleUtterance { text: "per cortesia apri {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "lancia subito {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.75 },
    ExampleUtterance { text: "mi lanceresti {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "puoi lanciare {app} per me", args: r#"{"app_name": "{app}"}"#, weight: 0.75 },
    ExampleUtterance { text: "avvia adesso {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.6 },
    ExampleUtterance { text: "mi avvii {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "riesci ad avviare {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "fai partire adesso {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.6 },
    ExampleUtterance { text: "riesci a far partire {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.85 },
    ExampleUtterance { text: "fammi usare {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "voglio poter usare {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "mi piacerebbe usare {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "devo usare {app}aprilo", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "ho bisogno di usare {app}puoi aprirlo", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "mostrami {app} sullo schermo", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "fammi vedere {app} sullo schermo", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "apri subito l app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "apriresti l app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "è possibile aprire l app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "riesci ad aprire l app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "mi puoi aprire l app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "avvia adesso l app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "lancia per me l app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "fai partire l app {app}grazie", args: r#"{"app_name": "{app}"}"#, weight: 0.75 },
    ExampleUtterance { text: "manda in esecuzione l app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "carica l app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "esegui l app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "attiva l app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "entra nell app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "fammi entrare nell app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "voglio entrare nell app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "vai nell app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "portami nell app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "passa all app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "fammi passare all app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "vorrei passare all app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "torna all app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "metti in primo piano l app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "porta in primo piano l app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "fai comparire sullo schermo l app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "voglio vedere sullo schermo l app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "mi serve l app {app} sullo schermo", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "mostrami la schermata dell app {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "apri {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "apri la foto{app}", args: r#"{"app_name": "{app}"}"#, weight: 0.75 },
    ExampleUtterance { text: "avvia il {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.6 },
    ExampleUtterance { text: "puoi aprire le impostazioni", args: r#"{"app_name": "Settings"}"#, weight: 0.75 },
    ExampleUtterance { text: "avvia mappe", args: r#"{"app_name": "Maps"}"#, weight: 0.6 },
    ExampleUtterance { text: "fai partire il lettore musicale", args: r#"{"app_name": "Music Player"}"#, weight: 0.6 },
    ExampleUtterance { text: "esegui {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "apri la posta", args: r#"{"app_name": "Email"}"#, weight: 0.75 },
    ExampleUtterance { text: "avvia {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.6 },
    ExampleUtterance { text: "apri l app calcolatrice", args: r#"{"app_name": "Calculator"}"#, weight: 0.95 },
    ExampleUtterance { text: "lancia {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.6 },
    ExampleUtterance { text: "puoi avviare l app foto{app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "fai partire {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.6 },
    ExampleUtterance { text: "lancia il mio lettore musicale", args: r#"{"app_name": "Music Player"}"#, weight: 0.6 },
    ExampleUtterance { text: "apri la galleria", args: r#"{"app_name": "Gallery"}"#, weight: 0.75 },
    ExampleUtterance { text: "apri l app orologio", args: r#"{"app_name": "Clock"}"#, weight: 0.95 },
    ExampleUtterance { text: "avvia l app telefono", args: r#"{"app_name": "Phone"}"#, weight: 0.95 },
    ExampleUtterance { text: "apri messaggi", args: r#"{"app_name": "Messages"}"#, weight: 0.75 },
    ExampleUtterance { text: "puoi aprire {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.75 },
    ExampleUtterance { text: "avvia l app note", args: r#"{"app_name": "Notes"}"#, weight: 0.85 },
    ExampleUtterance { text: "avvia il {app}io", args: r#"{"app_name": "{app}"}"#, weight: 0.75 },
    ExampleUtterance { text: "fai partire l app della palestra", args: r#"{"app_name": "Fitness"}"#, weight: 0.95 },
    ExampleUtterance { text: "apri il gestore dei file", args: r#"{"app_name": "Files"}"#, weight: 0.75 },
    ExampleUtterance { text: "voglio usare {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "mostrami la foto{app}", args: r#"{"app_name": "{app}"}"#, weight: 0.6 },
    ExampleUtterance { text: "fammi vedere la calcolatrice", args: r#"{"app_name": "Calculator"}"#, weight: 0.6 },
    ExampleUtterance { text: "mi servono le mappe", args: r#"{"app_name": "Maps"}"#, weight: 0.6 },
    ExampleUtterance { text: "vai su {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.6 },
    ExampleUtterance { text: "ho bisogno dell app della banca", args: r#"{"app_name": "Banking"}"#, weight: 0.85 },
    ExampleUtterance { text: "passa a {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.95 },
    ExampleUtterance { text: "voglio controllare {app}", args: r#"{"app_name": "{app}"}"#, weight: 0.75 },
    ExampleUtterance { text: "apri il lettore musicale", args: r#"{"app_name": "Music Player"}"#, weight: 0.75 },
    ExampleUtterance { text: "fammi entrare nelle impostazioni", args: r#"{"app_name": "Settings"}"#, weight: 0.75 },
];

pub struct OpenSkill;

impl OpenSkill {
    pub fn new() -> Self {
        Self
    }
}

impl Default for OpenSkill {
    fn default() -> Self {
        Self::new()
    }
}

/// What may come before the verb in a request: "please open spotify", "can
/// you launch the camera". A verb anywhere else ("is the shop open", "what
/// time does the museum open") is a sentence about opening, not a request.
const LEADS: &[&[&str]] = &[
    &["please"],
    &["can", "you"],
    &["could", "you"],
    &["would", "you"],
    &["will", "you"],
    &["ari"],
    &["hey"],
    &["ok"],
    &["okay"],
    &["per", "favore"],
    &["per", "piacere"],
    &["puoi"],
    &["potresti"],
    &["mi"],
];

/// Where the launch verb is, when it opens the request.
fn trigger_index(words: &[&str]) -> Option<usize> {
    let mut i = 0;
    while let Some(lead) = LEADS.iter().find(|lead| words[i..].starts_with(lead)) {
        i += lead.len();
    }
    words.get(i).filter(|w| TRIGGER_WORDS.contains(w)).map(|_| i)
}

fn extract_target(input: &str) -> Option<String> {
    let words: Vec<&str> = input.split_whitespace().collect();
    let i = trigger_index(&words)?;
    let target = &words[i + 1..];
    (!target.is_empty()).then(|| target.join(" "))
}

/// Does `target` resolve to one of `apps`? Mirrors the Android
/// `AppLauncher.findApp` ladder so the engine and the launcher agree on what
/// counts as "an installed app":
/// 1. exact (case-insensitive) label match
/// 2. label starts with target
/// 3. label contains every word of target (any order)
/// 4. package name contains every word of target (last resort)
fn target_matches_app(target: &str, apps: &[AppEntry]) -> bool {
    let needle = target.trim().to_lowercase();
    if needle.is_empty() {
        return false;
    }
    let words: Vec<&str> = needle.split_whitespace().filter(|w| !w.is_empty()).collect();

    apps.iter().any(|a| a.label.to_lowercase() == needle)
        || apps.iter().any(|a| a.label.to_lowercase().starts_with(&needle))
        || apps.iter().any(|a| {
            let label = a.label.to_lowercase();
            words.iter().all(|w| label.contains(w))
        })
        || apps.iter().any(|a| {
            let pkg = a.package.to_lowercase();
            words.iter().all(|w| pkg.contains(w))
        })
}

impl Skill for OpenSkill {
    fn id(&self) -> &str {
        "open"
    }

    fn description(&self) -> &str {
        "Opens or launches apps by name. Use when the user asks to open, launch, start, run, fire up, or boot up an application — but ALSO when they want to use, pull up, bring up, or jump into an app without naming a launch verb. Phrases like 'I want to use spotify', 'show me the camera', 'bring up the calculator', 'I need maps', 'jump into telegram', 'where is my banking app', 'switch to chrome' all belong here. The app_name parameter is the app the user wants to interact with."
    }

    fn specificity(&self) -> Specificity {
        Specificity::Medium
    }

    fn parameters_schema(&self) -> &str {
        r#"{"type": "object", "properties": {"app_name": {"type": "string", "description": "Name of the app to open."}}, "required": ["app_name"]}"#
    }

    fn example_utterances(&self) -> &[ExampleUtterance] {
        OPEN_EXAMPLES_EN
    }

    fn example_utterances_for(&self, locale: &str) -> &[ExampleUtterance] {
        match locale {
            "it" => OPEN_EXAMPLES_IT,
            _ => OPEN_EXAMPLES_EN,
        }
    }

    fn score(&self, input: &str, ctx: &SkillContext) -> f32 {
        let words: Vec<&str> = input.split_whitespace().collect();
        if trigger_index(&words).is_none() {
            return 0.0;
        }
        match extract_target(input) {
            None => 0.3,
            Some(target) => {
                // No inventory pushed (Linux, headless, pre-hydration): keep the
                // legacy "any target is an app" behaviour so nothing regresses.
                if ctx.installed_apps.is_empty() || target_matches_app(&target, &ctx.installed_apps) {
                    0.9
                } else {
                    // Target names no installed app — almost certainly a smart-home
                    // device or other intent. Step aside so Home Assistant (or the
                    // router / assistant) can claim it.
                    0.0
                }
            }
        }
    }

    fn execute(&self, input: &str, ctx: &SkillContext) -> Response {
        let words: Vec<&str> = input.split_whitespace().collect();
        if trigger_index(&words).is_none() {
            // Reached from the fallback tier AND from router/assistant dispatch
            // when a no-launch-verb utterance is routed here with no usable
            // app_name. All of those tiers treat this sentinel as "declined" and
            // keep routing, so returning it here never surfaces to the user.
            return Response::Action(serde_json::json!({ "v": 1, "_ari_no_match": true }));
        }
        match extract_target(input) {
            // `speak` is omitted deliberately — the frontend owns the
            // platform-appropriate phrasing ("Opening Spotify" on Android) and the
            // "couldn't find an app" failure message.
            Some(target) => Response::Action(serde_json::json!({
                "v": 1,
                "launch_app": target,
            })),
            None => Response::Text(
                match ctx.locale.as_str() {
                    "it" => "Cosa vuoi che apra?",
                    _ => "What would you like me to open?",
                }
                .to_string(),
            ),
        }
    }

    /// Typed-args path, for a dispatch that carries the
    /// `app_name` slot directly so we skip `extract_target`'s trigger-
    /// word scan and use the model's value verbatim. Falls back to
    /// `execute` when the args JSON is missing the field or the model
    /// emitted something unparseable.
    fn execute_with_args(
        &self,
        input: &str,
        args_json: &str,
        ctx: &SkillContext,
    ) -> Response {
        let app_name = serde_json::from_str::<serde_json::Value>(args_json)
            .ok()
            .and_then(|v| v.get("app_name").and_then(|n| n.as_str()).map(String::from))
            .filter(|s| !s.trim().is_empty());

        match app_name {
            Some(name) => Response::Action(serde_json::json!({
                "v": 1,
                "launch_app": name,
            })),
            None => self.execute(input, ctx),
        }
    }

    /// Unconditional last resort: when nothing else claims an "open X", fire so
    /// the frontend's launcher can produce the localized "couldn't find an app"
    /// reply. The engine orders this AFTER gated integrations (e.g. Home
    /// Assistant), so a configured smart-home forward always wins first.
    fn fallback_tier(&self) -> Option<FallbackTier> {
        Some(FallbackTier { requires_setting: None })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> SkillContext {
        SkillContext::default()
    }

    fn app(label: &str, package: &str) -> AppEntry {
        AppEntry { label: label.to_string(), package: package.to_string() }
    }
    fn inventory() -> Vec<AppEntry> {
        vec![
            app("Spotify", "com.spotify.music"),
            app("Google Chrome", "com.android.chrome"),
            app("Camera", "com.android.camera"),
        ]
    }
    fn ctx_with(apps: Vec<AppEntry>) -> SkillContext {
        let mut c = SkillContext::default();
        c.installed_apps = apps;
        c
    }

    #[test]
    fn score_matching_app_is_high() {
        let s = OpenSkill::new();
        assert_eq!(s.score("open spotify", &ctx_with(inventory())), 0.9);        // exact label
        assert_eq!(s.score("open chrome", &ctx_with(inventory())), 0.9);         // label contains word
        assert_eq!(s.score("open chrome google", &ctx_with(inventory())), 0.9);  // all-words, any order
    }

    #[test]
    fn score_non_app_target_steps_aside() {
        let s = OpenSkill::new();
        assert_eq!(s.score("open the main bedroom blinds", &ctx_with(inventory())), 0.0);
        assert_eq!(s.score("open the garage door", &ctx_with(inventory())), 0.0);
    }

    #[test]
    fn score_empty_inventory_preserves_legacy() {
        let s = OpenSkill::new();
        assert_eq!(s.score("open the main bedroom blinds", &SkillContext::default()), 0.9);
        assert_eq!(s.score("open spotify", &SkillContext::default()), 0.9);
    }

    #[test]
    fn score_trigger_without_target_unchanged() {
        let s = OpenSkill::new();
        assert_eq!(s.score("open", &ctx_with(inventory())), 0.3);
        assert_eq!(s.score("what time is it", &ctx_with(inventory())), 0.0);
    }

    #[test]
    fn matcher_ladder_hits_and_misses() {
        let inv = inventory();
        assert!(target_matches_app("spotify", &inv));           // exact (ci)
        assert!(target_matches_app("goog", &inv));              // prefix of "google chrome"
        assert!(target_matches_app("chrome google", &inv));     // all words, any order
        assert!(target_matches_app("camera", &inv));            // exact
        assert!(!target_matches_app("the main bedroom blinds", &inv));
        assert!(!target_matches_app("", &inv));
    }

    // Scoring: trigger + target = 0.9, trigger alone = 0.3, no trigger = 0.0

    #[test]
    fn score_with_target() {
        let skill = OpenSkill::new();
        assert_eq!(skill.score("open spotify", &ctx()), 0.9);
        assert_eq!(skill.score("launch the camera", &ctx()), 0.9);
        assert_eq!(skill.score("start firefox", &ctx()), 0.9);
        assert_eq!(skill.score("run my app", &ctx()), 0.9);
    }

    #[test]
    fn score_trigger_without_target() {
        let skill = OpenSkill::new();
        assert_eq!(skill.score("open", &ctx()), 0.3);
        assert_eq!(skill.score("launch", &ctx()), 0.3);
    }

    #[test]
    fn score_zero_no_trigger() {
        let skill = OpenSkill::new();
        assert_eq!(skill.score("what time is it", &ctx()), 0.0);
        assert_eq!(skill.score("hello", &ctx()), 0.0);
        assert_eq!(skill.score("spotify", &ctx()), 0.0);
    }

    #[test]
    fn execute_single_word_target() {
        let skill = OpenSkill::new();
        match skill.execute("open spotify", &ctx()) {
            Response::Action(v) => {
                assert_eq!(v["v"], 1);
                assert_eq!(v["launch_app"], "spotify");
                // speak is intentionally absent — frontend produces the text.
                assert!(v.get("speak").is_none());
            }
            other => panic!("expected Action, got {other:?}"),
        }
    }

    #[test]
    fn execute_multi_word_target() {
        let skill = OpenSkill::new();
        match skill.execute("open file manager", &ctx()) {
            Response::Action(v) => {
                assert_eq!(v["v"], 1);
                assert_eq!(v["launch_app"], "file manager");
            }
            other => panic!("expected Action, got {other:?}"),
        }
    }

    #[test]
    fn execute_takes_everything_after_trigger() {
        let skill = OpenSkill::new();
        match skill.execute("launch the camera app", &ctx()) {
            Response::Action(v) => assert_eq!(v["launch_app"], "the camera app"),
            other => panic!("expected Action, got {other:?}"),
        }
    }

    #[test]
    fn execute_no_target_asks_for_clarification() {
        let skill = OpenSkill::new();
        match skill.execute("open", &ctx()) {
            Response::Text(s) => assert_eq!(s, "What would you like me to open?"),
            other => panic!("expected Text, got {other:?}"),
        }
    }

    #[test]
    fn extract_target_picks_first_trigger() {
        // "please open the app" — "open" is at index 1, target = "the app"
        assert_eq!(extract_target("please open the app"), Some("the app".to_string()));
    }

    #[test]
    fn extract_target_returns_none_for_no_trigger() {
        assert_eq!(extract_target("spotify please"), None);
    }

    #[test]
    fn specificity_is_medium() {
        assert_eq!(OpenSkill::new().specificity(), Specificity::Medium);
    }

    #[test]
    fn execute_with_args_uses_app_name_directly() {
        // Router-extracted args bypass the trigger-word scan entirely;
        // even an utterance with no "open"/"launch"/etc. keyword gets
        // routed to the right app when the model picked the slot.
        let skill = OpenSkill::new();
        let response = skill.execute_with_args(
            "fire up spotify",
            r#"{"app_name":"Spotify"}"#,
            &ctx(),
        );
        match response {
            Response::Action(v) => {
                assert_eq!(v["launch_app"], "Spotify");
                assert_eq!(v["v"], 1);
            }
            other => panic!("expected Action, got {other:?}"),
        }
    }

    #[test]
    fn execute_with_args_falls_back_when_app_name_missing() {
        // Empty args object, malformed JSON, or whitespace-only
        // app_name should fall through to the keyword-scan path so the
        // skill behaves as if the router had emitted no args.
        let skill = OpenSkill::new();
        let response = skill.execute_with_args("open the camera", "{}", &ctx());
        match response {
            Response::Action(v) => assert_eq!(v["launch_app"], "the camera"),
            other => panic!("expected Action via fallback, got {other:?}"),
        }
    }

    #[test]
    fn execute_with_args_falls_back_on_blank_app_name() {
        let skill = OpenSkill::new();
        let response = skill.execute_with_args(
            "launch firefox",
            r#"{"app_name":"   "}"#,
            &ctx(),
        );
        match response {
            Response::Action(v) => assert_eq!(v["launch_app"], "firefox"),
            other => panic!("expected Action via fallback, got {other:?}"),
        }
    }

    #[test]
    fn italian_router_examples() {
        let skill = OpenSkill::new();
        let it = skill.example_utterances_for("it");
        let en = skill.example_utterances_for("en");
        assert!(
            !it.iter().any(|e| en.iter().any(|x| x.text == e.text)),
            "an English phrase leaked into the Italian arm"
        );
        assert_ne!(it, en, "Italian examples are distinct from English");
        assert!(it.iter().any(|e| e.text == "apri {app}" && e.args == r#"{"app_name": "{app}"}"#),
            "Italian phrase binds the app slot to the canonical app_name");
        assert!(it.iter().all(|e| e.args.contains("app_name")), "every open example supplies app_name");
        // An Italian example naming an app in Italian must still carry the
        // canonical English app_name — the value feeds locale-agnostic app
        // resolution, not display.
        assert!(
            it.iter().any(|e| e.text == "apri la posta"
                && e.args == r#"{"app_name": "Email"}"#),
            "an Italian app word must resolve to its English canonical name"
        );
        assert!(en.iter().any(|e| e.text == "open {app}"), "English arm is parametrised");
        assert_eq!(skill.example_utterances_for("fr"), en, "unknown locale falls back to English");
    }

    #[test]
    fn execute_no_target_spanish_falls_back_to_english() {
        let skill = OpenSkill::new();
        let mut es = SkillContext::default();
        es.locale = "es".to_string();
        match skill.execute("open", &es) {
            Response::Text(s) => assert_eq!(s, "What would you like me to open?"),
            other => panic!("expected Text, got {other:?}"),
        }
    }

    #[test]
    fn italian_imperative_clitic_forms_trigger_open() {
        let skill = OpenSkill::new();
        let mut ctx = SkillContext::default();
        ctx.locale = "it".to_string();
        // `aprimi X` = imperative `apri` + clitic `mi`. Natural Italian that
        // the plain `apri` trigger misses entirely.
        assert!(skill.score("aprimi duolingo", &ctx) >= 0.8, "aprimi must trigger open");
        assert!(skill.score("avviami spotify", &ctx) >= 0.8, "avviami must trigger open");
    }

    #[test]
    fn execute_no_trigger_declines_for_fallback() {
        // Reached only via the fallback tier. With no trigger word, decline so the
        // engine keeps looking instead of asking "what would you like me to open?".
        match OpenSkill::new().execute("what is the weather like", &ctx()) {
            Response::Action(v) => {
                assert_eq!(v["_ari_no_match"], true);
                assert!(v.get("launch_app").is_none());
            }
            other => panic!("expected _ari_no_match Action, got {other:?}"),
        }
    }

    #[test]
    fn a_sentence_about_opening_is_not_a_request() {
        let skill = OpenSkill::new();
        assert_eq!(skill.score("is the museum open on sundays", &ctx()), 0.0);
        assert_eq!(skill.score("is the shop open", &ctx()), 0.0);
        assert_eq!(skill.score("i forgot to open the post", &ctx()), 0.0);
        match skill.execute("is the shop open", &ctx()) {
            Response::Action(v) => assert_eq!(v["_ari_no_match"], true),
            other => panic!("expected _ari_no_match Action, got {other:?}"),
        }
    }

    #[test]
    fn a_request_may_start_politely() {
        let skill = OpenSkill::new();
        assert_eq!(skill.score("can you please open spotify", &ctx()), 0.9);
        assert_eq!(extract_target("hey ari launch the camera"), Some("the camera".to_string()));
        assert_eq!(extract_target("per favore apri spotify"), Some("spotify".to_string()));
    }

    #[test]
    fn execute_trigger_and_target_still_launches() {
        match OpenSkill::new().execute("open the main bedroom blinds", &ctx()) {
            Response::Action(v) => assert_eq!(v["launch_app"], "the main bedroom blinds"),
            other => panic!("expected launch_app Action, got {other:?}"),
        }
    }

    #[test]
    fn fallback_tier_is_unconditional() {
        assert_eq!(
            OpenSkill::new().fallback_tier(),
            Some(FallbackTier { requires_setting: None }),
        );
    }
}
