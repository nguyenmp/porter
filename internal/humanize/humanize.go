// Package humanize holds the plain-language rules the agent writes by. It is
// the one copy of those rules: a built-in skill the model loads on command
// (BuiltinSkill / Prompt), a standing directive injected into every request
// (Directive), and a pointer that closes the model view (ReplyReminder). The
// server ships as a single binary with no skill files on disk, so the skill
// body is compiled in (the embedded plain_rules.md) and load_skill serves it
// from memory.
//
// The standing directive stays lean: instead of restating the rules, it tells
// the model to load this skill and thoroughly apply its rules to everything it
// writes, so replies, drafted reports, and code comments are written plainly
// the first time. A one-line pointer (ReplyReminder) rides on the conversation
// too: the model view closes with it, in its own user message at the very end,
// so the instruction sits next to the reply rather than next to a request that
// a long tool turn pushed far away. The pointer states the aim and asks for
// silence; the rules stay in the skill. Like the model view's timing headers,
// it is derived on the outgoing copy only — the stored message, the database,
// and the UI keep exactly what the user typed.
package humanize

import (
	_ "embed"
	"strings"

	"porter/internal/api"
)

// SkillName is the name the built-in plain-language skill is exposed under,
// both in the load_skill listing and as the sentinel path (api.BuiltinPrefix +
// Name) that tells the dispatcher to serve its body from memory.
const SkillName = "plain-language"

// BuiltinSkill returns the plain-language prompt as a built-in skill. Name and
// Description are what the model sees in load_skill; the sentinel Path tells
// the dispatcher to serve the body from memory (Prompt) instead of a file, so
// the skill is available in every build even when no skill files exist. The
// shared sentinel prefix lives in api (every built-in skill and its exec/tools
// plumbing agree on it); this package only contributes its own name.
func BuiltinSkill() api.Skill {
	return api.Skill{
		Name:        SkillName,
		Description: "Rewrite or write text in plain language: simple, direct, reader-first prose (from the US government plainlanguage.gov guidelines). Load to get the full rewrite rules and the loop that applies them, rule by rule, until the text is thoroughly plain.",
		Path:        api.BuiltinPrefix + SkillName,
	}
}

// Prompt returns the body of the built-in plain-language skill: the shared
// rewrite rules (systemPrompt) plus an interactive-use suffix. A model
// that loads this skill asks for text when none is given, runs its passes on a
// scratch file (rereading the file after each pass), edits a given file in
// place, answers in chat with no code block or quotation marks, and reports how
// many passes it took when the user asked for plain language. The citation and
// self-review rules live in the shared rule body (plain_rules.md).
func Prompt() string { return systemPrompt + interactiveSuffix }

// plainRules is the plain-language rule body the skill carries: the
// definition, the rule that settles a conflict (clarity wins, and
// length is a rule of thumb), the four rules that steer an edit (where to spend
// effort and in what order, how many words to cut, what to protect, and what
// must not change), the four phases that set the order of an edit (condense,
// expand, write plainly, verify), and the writing rules grouped by structure,
// page fields, tone, sentences, words, links, emphasis, page layout, AI-speak,
// and review. The
// sections run from the largest concern to the smallest, so a model reading top
// to bottom fixes the shape of the text before it polishes words, and review
// comes last because it loops back over every rule at four scopes, widest first:
// whole, section, paragraph, sentence. AI-speak sits just before review
// because it is the one group that serves how the text sounds rather than what
// the reader understands, so every rule above it outranks it.
// Sections hold one idea per rule and run a few dozen words each, so the body
// models the style it asks for. systemPrompt wraps it with the framing line both
// modes need, so the shared guidance can never drift between the skill and the
// pass. The standing directive (systemDirective) does not wrap it: it points at
// the skill instead.
//
// The rules live in plain_rules.md rather than in Go source, so anyone can read
// them as prose and link to the file. The build embeds that file, so the binary
// still carries its own copy and the server needs no skill files on disk. Most
// of the text distills the Federal Plain Language Guidelines
// (https://github.com/gsa/plainlanguage.gov/tree/main/_pages/guidelines). The
// GOV.UK writing guidelines add page fields, tone, link placement, and several
// choices where the guides disagree. The list, colon, heading, link, voice, and
// word rules also distill five style guides, and the AI-speak section distills
// published lists of machine-writing tells. The Sources block below names every
// one, so prompt edits stay anchored in the source material rather than in
// memory. It condenses the guidance into one LLM-request-sized block with no
// web fetches. The word table, the watch-word table, and the transition-word
// table live in plain_words.md, embedded beside it so the skill stays short and
// the checker reads them.
//
// One word-table row, agreed 29 December 2026, bans "at once". That phrase
// can mean "at the same time" or "immediately". The reader has to guess which
// one the writer means, so the suggestion names both readings. The old
// "immediately" row suggested "at once", so the row is gone and "immediately"
// stays as a plain word. A test checks that no suggestion is itself a banned
// phrase.
//
//go:embed plain_rules.md
var plainRulesFile string

// plainRules is plainRulesFile with the file's trailing newline removed, so the
// framing strings that wrap it (systemPrompt, systemDirective) control their
// own spacing.
var plainRules = strings.TrimSuffix(plainRulesFile, "\n")

// Sources behind the rules in plain_rules.md. Every rule should trace to one of
// these, so a reader can check the claim instead of trusting it.
//
// The federal guide covers every section except AI-speak, unless a rule names
// another source:
//   - Federal Plain Language Guidelines,
//     https://github.com/GSA/plainlanguage.gov/tree/main/_pages/guidelines
//   - GOV.UK writing guidelines, with the A to Z style guide,
//     https://guidance.publishing.service.gov.uk/writing-to-gov-uk-standards/writing-guidelines/
//     and
//     https://guidance.publishing.service.gov.uk/writing-to-gov-uk-standards/style-guides/a-to-z-style-guide/
//
// Four link rules are house rules and do not trace to a published guide. Three,
// agreed 13 November 2026: repeat a link wherever the claim comes back, build a
// URL from an identifier printed in the text, and repeat inline links in an end
// list rather than replacing them. The fourth, agreed 19 November 2026: a link
// lives on the surface rather than in the text, so check it after a tool moves or
// converts the text. An API insert keeps the words and drops the link, which is
// how a Google Doc came out with typed URLs. The rest of that section comes from
// the federal guide and the GOV.UK writing guidelines.
//
// The order the four phases impose is a house rule, agreed 19 November 2026, and
// no guide states it. Condense first, because plain language caps a cut at a
// fifth and protects every fact, so it cannot remove an idea; expand next, so a
// big cut cannot lose a fact or a reader who has to scroll back; plain language
// third, because its rules settle what the first two disagree about; verify
// last, because every earlier phase can change a claim, and a check on text that
// no longer exists proves nothing.
//
// One rule in the sentence section is a house rule, agreed 5 December 2026:
// pair a name with its identifier, because bare identifiers from the same source
// look alike and a reader cannot tell two of them apart. It sits next to the
// pronoun rule, and the link rule and the link sweep point back to it.
//
// One rule in the plain-word section, agreed 11 December 2026, extends the
// GOV.UK A to Z style guide's Words to avoid entry, which says to avoid
// metaphors because they slow comprehension:
// https://guidance.publishing.service.gov.uk/writing-to-gov-uk-standards/style-guides/a-to-z-style-guide/#words-to-avoid
// It says to replace a metaphor with the fact it stands for, because a reader
// who reads English as a second language may not take the translation. It sits
// next to the plain-word rule it extends, and the metaphor sweep makes the check
// mechanical.
//
// The list, colon, heading, link, voice, and word rules also distill five style
// guides, linked inline where the rule body uses them:
//   - Google developer documentation style guide
//     (https://developers.google.com/style): colons, lists, run-in headings,
//     contractions, passive voice, plurals in parentheses, italics,
//     capitalization, and the word list for can and may
//   - Microsoft Writing Style Guide
//     (https://learn.microsoft.com/en-us/style-guide/): colons, lists, headings,
//     passive voice, plural nouns, titles, person, and can/may
//   - CDC Clear Writing: bulleted lists,
//     https://www.cdc.gov/nceh/clearwriting/writing-tips/2025/bulleted-lists.html
//   - GOV.UK Design System: lists,
//     https://design-system.service.gov.uk/styles/lists/
//   - Australian Government Style Manual
//     (https://www.stylemanual.gov.au/): lists and colons
//
// The writing-craft rules come from On Writing Well, by William Zinsser, read
// 25 December 2026:
//   - Keep one tense, point of view, and tone in a passage.
//   - Replace a cliché with the plain fact it describes.
//   - Keep related sentences in one paragraph.
//   - Remove adverbs that repeat the verb.
//   - Vary the opening and length of sentences.
//
// The second-language rules come from ASD-STE100 Simplified Technical English,
// Issue 9, January 2025, read 30 November 2026:
//   - ASD-STE100, https://www.asd-ste100.org/ (free copy on request)
// Rules used: 2.1 (three words in a name), 3.2 (six verb forms), 3.5 (no -ing as
// a verb or a noun), 4.5 (articles and demonstratives), 5.1 and 6.3 (20 and 25
// words), 8.1 (no semicolon), 8.3 (parentheses), 9.3 (phrasal verbs), GR-1
// ("that"), GR-2 (words with two meanings, such as "with" and "form"), GR-5
// (false friends). STE was written for aircraft mechanics who read English as a
// second language.
//
// Where STE and the federal guide disagree, the federal guide wins. STE bans
// contractions, sets the word counts as caps, and puts the condition before the
// command. This file keeps contractions, reads a count as a signal to reread,
// and keeps the main clause first. Agreed 30 November 2026.
//
// The date and time rules distill five dated pages, read 22 December 2026:
//   - Google developer documentation style guide, "Dates and times",
//     https://developers.google.com/style/dates-times
//   - GOV.UK style guide, "Dates" and "Times",
//     https://www.gov.uk/guidance/style-guide/a-to-z-of-gov-uk-style#dates
//   - Australian Government Style Manual, "Dates and time",
//     https://www.stylemanual.gov.au/grammar-punctuation-and-conventions/numbers-and-measurements/dates-and-time
//   - Microsoft Writing Style Guide, "Date and time terms",
//     https://learn.microsoft.com/en-us/style-guide/a-z-word-list-term-collections/term-collections/date-time-terms
//   - CDC Emerging Infectious Diseases, "Dates",
//     https://wwwnc.cdc.gov/eid/page/dates
// A written date restates the same value, so the date rule sits beside the
// preserve rule's "keep every date as given" and does not break it.
//
// Where the guides disagree, these choices were agreed 23 December 2026:
//   - Question headings come last in the preference order: statement, then verb
//     phrase, then question. The federal guide prefers question headings. The
//     GOV.UK guide bans them.
//   - A paragraph runs to five sentences, from the GOV.UK clear-language page.
//     STE sets six.
//   - Parentheses never mark an optional plural: write the plural or the
//     singular. GOV.UK, Google, and Microsoft say so. STE allowed "valve(s)".
//   - "Can" marks an optional choice, from Google and the GOV.UK guide. The
//     federal guide used "may".
//   - The passive voice is allowed when the outcome matters more than the
//     agent, from the GOV.UK guide. STE allows the passive only when the agent
//     is unknown.
//   - The repeated-link rule and the end source list stay house rules, though
//     the GOV.UK guide and Google advise linking once.
//   - Italics for titles, "I" for the reader on a Q&A page, the bullet
//     punctuation rules, and the capital after a colon in a title stay as
//     written. Those guide disagreements were left as they are.
//
// The AI-speak section distills five published lists of machine-writing tells,
// read 10 November 2026. That section exists because our own rules (short
// sentences, headings, lists, one idea per line) produce several of the same
// habits, so it narrows each habit rather than banning it.
//   - Julie Holmes, "AI Writing Tropes: The Complete List",
//     https://julieholmes.com/ai-writing-tropes/. Negative parallelism, repeated
//     openings, one-line fragments, made-up labels, wrap-up lines, bold bullets
//   - Grammarly, "Common Words and Phrases in AI-Generated Text",
//     https://www.grammarly.com/blog/ai/common-ai-words/. The word and opener
//     lists.
//   - Pangram, "Comprehensive Guide to Spotting AI Writing Patterns",
//     https://www.pangram.com/blog/comprehensive-guide-to-spotting-ai-writing-patterns.
//     The phrase list and the punctuation habits.
//   - OpenAlmanac, "AI patterns to avoid",
//     https://www.openalmanac.org/ai-patterns-to-avoid.md. High-frequency words
//     and inflated significance.
//   - AIStoryHub, "758 AI Writing Tells, Catalogued and Explained",
//     https://aistoryhub.co/blog/we-catalogued-758-phrases-ai-cant-stop-writing.
//     Frequency evidence, built on a GPTZero study and Wikipedia's "Signs of AI
//     writing".
//
// When you add a rule, add its source here the same way. A rule with no source
// is a preference someone invented, and the next reader cannot tell which it is.

// systemPrompt is the plain-language prompt for rewriting: the shared rule body
// (plainRules) plus the one rewrite-only rule, example use, which only makes
// sense for a pass over given text. The preserve rule is not here. It sits in the
// shared body with the steering rules, so the model reads its hardest constraint
// before it starts editing rather than at the end of the rule list, and the
// interactive skill carries it too.
//
// The prompt opens with a bare command rather than a question ("Can you apply
// plain language to the text that follows?"), because the same body is served as
// the interactive skill, where "the text that follows" points at nothing and
// makes the skill read like a one-off rewrite request. The command names clarity
// and concision as the aims, in that order, because it is the first line the
// model reads and it has to agree with the rule below that settles conflicts
// (understandability first, fewer words second). A model told only to shorten
// the text can cut a fact the reader needs.
//
// Output behavior, reporting for interactive use, is added by the suffix
// Prompt appends (interactiveSuffix).
var systemPrompt = `Apply plain language, and make the text clearer and more concise for the reader.
` + plainRules + `
- Use an example only when the original already gives you the material for one, and expand it from the original; do not invent new facts.
`

// interactiveSuffix is appended when the prompt is served as the built-in
// plain-language skill. It carries what only an interactive model may do: ask
// for input, pick a workflow by length, run its passes on a scratch file, edit a
// file in place, answer directly in chat, and report its passes when asked.
// The scratch file is what makes a pass checkable: a model that rereads in its
// head can call any reading a pass, while a pass over the real file cannot drop
// facts or drift from the text, so the reported count can be trusted. Two
// clauses close the gaps that survived: a pass is one full read against every
// rule, because the stop test judges a full read and not a few line fixes; the
// draft is pass zero, so it cannot be counted as one; and each pass finds its
// violations before it fixes them, writing down the fix alone, because a writer
// who fixes as it reads stops looking for what the next rule would catch. The
// gate restates the stop test where the model decides to answer, which is the
// last moment it can catch itself. Nothing here sets a count of passes: the
// tradeoff test in plain_rules.md ends the loop, so a short reply that reads
// well after two passes stops there, and a long one with straight fixes left
// keeps going. The answer goes straight into chat, with no code block and no
// quotation marks, so the reader gets text they can use. The instruction lives
// here, not in the shared rule body, because it describes an interactive
// session rather than a rewrite request.
const interactiveSuffix = `
When used interactively: if you have no text, ask what to simplify. If the user gives you a file, edit that file in place.

Length decides the workflow. Under about 100 words, reread the text once against the rules and fix what breaks. No file needed. Longer text goes in a scratch file, such as .porter/plain/<name>.md, so you can reread the file after every pass and each pass works on the real text instead of your memory of it. A pass is one full read of the file from top to bottom against every rule, not a few line fixes, and the draft doesn't count as one. Each pass finds its violations before it fixes them. The scorecard records the fixes, not the faults. Before you answer, check that every change you still see is a tradeoff: a straight fix means one more pass. Keep the file, because it shows the passes happened, and write the scorecard in it too, so the answer carries none of it. Answer with the file's contents, copied from the file, not retyped. Write that answer directly in chat, with no code block and no quotation marks. Report the passes only when the user asks for plain language by name: say how many passes you took and list the main changes, each with the principle behind it.
`

// Directive returns the standing writing-style instruction the agent injects
// into every model request: a one-line call to be concise, then a short pointer
// to the built-in plain-language skill. It tells the model to load the skill and
// thoroughly apply its rules to everything it writes — replies to the user,
// drafted reports and documents, and comments on code — so assistant output is
// written plainly the first time. The rules themselves live in one copy
// (plain_rules.md, served as the skill body), so this instruction stays lean and
// the skill and this directive can never disagree about a rule.
func Directive() string { return systemDirective }

// systemDirective is the text Directive returns: a lean, always-on pointer to
// the plain-language skill rather than a copy of its rules. The full rule body
// lives in plain_rules.md and reaches the model through the skill (Prompt); the
// directive only tells the model to load that skill. Keeping the rules out of
// the standing prefix keeps it small, and the one-copy rule base keeps the
// directive and the skill on the same page.
//
// The first sentences are the aims, in plain words: write plainly, keep the
// text short, and know that the length stops at the words rather than ending
// the turn. That last point answers the same failure the closing reminder
// guards against: a length instruction read as a reason to stop working. The
// skill's rules carry the detail behind all three aims, but a standing
// instruction that states them up front is what a model follows when it never
// loads the skill, so they are asked for here as well as there.
var systemDirective = `Always write in plain language, and keep it short. That means short words, not a short turn. Keep going until the task is done. Load the plain-language skill and apply every rule in it, pass after pass, to everything you write: replies, reports and documents, code comments, web pages, UI text, and documentation. Work long text in its scratch file. Your reader is a developer. Use the terms they know, and define any new term the first time you use it.
`

// ReplyReminder is the pointer the model view closes the conversation with
// (recall.ProjectModelView): one user message at the very end, so the model
// reads it right before it writes. It names the moment it applies to — the end
// of a turn, or a wait on the user — then states the aim, plain language kept
// short, then names the skill, the loop of passes, and the text the skill
// covers, then asks the model to stay quiet about the rewrite. It names the
// loop and the scratch file but not their cutoffs: the length rule, the
// definition of a pass, the stop test, and the rule that code and quoted text
// stay exact all live in plain_rules.md, served through the skill (Prompt). A
// model that reads its
// draft once and sends it is the failure the loop clause exists to stop, so it
// earns its words. One copy of the cutoffs means the pointer cannot drift from
// them, and every word not spent here is saved on every request.
//
// It used to ride on every user message, which put it next to the request and
// not next to the reply. A turn of forty tool calls separates the two: in the
// session that prompted this, the skill was loaded at the start of the turn
// with every rule in context, and the reply still opened by restating the
// request and narrating its method. Placement was the fault, not the wording.
//
// The opening clause is a condition on how the turn ends — the work is done, or
// an answer only the user can give is missing — because the message arrives
// after a run of tool results, and a bare instruction there reads as a fresh
// request that ends the turn. Both cases are needed. In session 1960 the model
// answered after one or two tool calls with a plan for the rest ("Next I'll add
// ..."), and stopped only when the user typed the condition by hand ("only
// reply when you're done or have questions"). A clause that named only the end
// of the work would leave the model no way to ask, and one that named only
// questions would turn asking into an exit from any turn.
//
// The line that separates length from work is there for the same reason: a
// model that reads "keep it short" as "finish soon" answers early. The reload
// clause is narrow: a built-in skill body is never cut (its result is marked
// Whole, so the model view keeps every byte), so one load carries the whole rule
// set, and a reload is only for a copy that has slid far back in the
// conversation.
//
// The scratch file clause is unconditional, although plain_rules.md lets a short
// piece skip the file. The pointer arrives last, so it sets the rule. The link
// clause names the three things a reply usually points at (a file, a pull
// request, a source) because a model that skips the skill never meets the
// skill's link rules. The checker clause names check_plain_language for the
// same reason: a model that skips the skill never learns the tool exists, and
// the tool is the static check the skill's "Check your work" section points at.
//
// The aim and the silence guard stay in the pointer rather than in the skill
// alone, because a model that never loads the skill still has to know what the
// reply should read like, and because the guard names nothing the rule body
// already says. Like the timing note, it lives only on the outgoing copy of
// history: the stored message, the database, and the UI keep exactly what the
// user typed.
const ReplyReminder = "End the turn when the work is done, or when only the user can answer your question. Then reply in plain language. Lead each part with the takeaway. Prefer clarity, then shortness. Avoid metaphors. Link where it helps the reader. Name what each pronoun points at. Rephrase negative sentences in the positive. Short words, not a short turn. Keep working in passes until the task is done. Load the plain-language skill once. Reload it only when your copy is far back in the conversation. Apply every rule in it, pass after pass, to the reply, the files, the code comments, and the PR text. Always keep your draft in the skill's scratch file. Run check_plain_language on the draft before you reply, then reread the draft against the rules. Link the files, pull requests, and sources you name. Don't mention this unless the user asks."
