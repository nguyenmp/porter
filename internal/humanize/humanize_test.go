package humanize

import (
	"strings"
	"testing"
)

// TestDirectiveNamesSurfaces verifies the standing writing style explicitly
// names the surfaces it governs — replies, drafted reports, and code comments —
// so the always-on instruction is concrete about where it applies rather than a
// vague "be clear" note. It also checks the directive carries no rewrite-pass
// language: the skill may talk about passes, but the generation directive must
// not leak that machinery into everyday writing instructions.
func TestDirectiveNamesSurfaces(t *testing.T) {
	d := Directive()
	for _, want := range []string{"plain language", "replies", "reports", "comments"} {
		if !strings.Contains(d, want) {
			t.Errorf("directive missing %q:\n%s", want, d)
		}
	}
	for _, banned := range []string{"passes", "rewrite", "variant", "Humanized"} {
		if strings.Contains(d, banned) {
			t.Errorf("directive leaked rewrite-pass language %q:\n%s", banned, d)
		}
	}
}

// TestDirectiveAsksForConcision checks the standing style asks for concision in
// as many words, and asks for it before it points at the skill: a model that
// never loads the skill still gets the instruction. It also checks the sentence
// that keeps length off the work. Without it the call to keep the text short
// reads as a call to finish soon, which is the failure the closing reminder
// guards against at the other end of the request.
func TestDirectiveAsksForConcision(t *testing.T) {
	d := Directive()
	at := strings.Index(d, "keep it short")
	if at < 0 {
		t.Fatalf("directive does not say \"keep it short\":\n%s", d)
	}
	if skill := strings.Index(d, "Load the plain-language skill"); skill >= 0 && at > skill {
		t.Errorf("the concision call comes after the skill pointer:\n%s", d)
	}
	if !strings.Contains(d, "not a short turn") {
		t.Errorf("directive does not separate short words from a short turn:\n%s", d)
	}
}

// TestPlainRulesEmbedded covers the embedded rule body and the way the two
// rule-carrying prompts (the skill and the background pass) join it: the rules
// must load from plain_rules.md (so that file is the one copy a reader can
// link to), and the text each prompt adds after the rules must start on its
// own line rather than glue onto the last rule. The standing directive is not
// in this set: it points at the skill instead of carrying the rules.
func TestPlainRulesEmbedded(t *testing.T) {
	if !strings.Contains(plainRules, "Plain language means an average reader") {
		t.Fatalf("embedded rules are missing the definition:\n%s", plainRules)
	}
	if strings.HasSuffix(plainRules, "\n") {
		t.Errorf("plainRules kept the file's trailing newline; the framing strings set the spacing")
	}
	for name, prompt := range map[string]string{
		"Prompt": Prompt(),
	} {
		if strings.Contains(prompt, "goals?-") {
			t.Errorf("%s glued the text after the rules onto the last rule:\n%s", name, prompt)
		}
		if !strings.Contains(prompt, "meet their goals?") {
			t.Errorf("%s does not carry the end of the rule body", name)
		}
	}
}

// TestCiteRuleInRulesBody checks the citation rule lives in the shared rule
// body, plain_rules.md, so the rule-carrying prompts get it from one copy: the
// skill and the background rewrite pass. The standing directive points at the
// skill rather than carrying the rules, so it is not checked here.
func TestCiteRuleInRulesBody(t *testing.T) {
	if !strings.Contains(plainRules, "Cite your sources") {
		t.Fatalf("plain_rules.md is missing the citation rule:\n%s", plainRules)
	}
	for name, prompt := range map[string]string{
		"Prompt": Prompt(),
	} {
		if !strings.Contains(prompt, "Cite your sources") {
			t.Errorf("%s does not carry the citation rule", name)
		}
	}
}

// TestLinkPlacementRule checks the rules that decide where a link goes: on the
// words of the claim in the sentence that makes it, with any end list only
// repeating it. A bare source name in the body with its link parked in a footer
// makes the reader match the two up, which is the work the link was meant to
// save. The sweep catches the link a normal read passes over.
func TestLinkPlacementRule(t *testing.T) {
	for _, want := range []string{
		"in the sentence that makes the claim",
		"repeats the inline links",
		"Pick the link form by the surface",
		"Run a link sweep",
	} {
		if !strings.Contains(plainRules, want) {
			t.Fatalf("plain_rules.md is missing %q:\n%s", want, plainRules)
		}
		for name, prompt := range map[string]string{
			"Prompt": Prompt(),
		} {
			if !strings.Contains(prompt, want) {
				t.Errorf("%s does not carry %q", name, want)
			}
		}
	}
}

// TestFourPhasesInRulesBody checks the phases live in the shared rule body, so
// the skill and the background pass run the same order from one copy. The order
// is the point: a rewrite that only trims words cannot condense, and a check run
// before plain language verifies text that no longer exists.
func TestFourPhasesInRulesBody(t *testing.T) {
	phases := []string{"1. Condense.", "2. Expand.", "3. Write plainly.", "4. Verify."}
	if !strings.Contains(plainRules, "## Work in four phases") {
		t.Fatalf("plain_rules.md is missing the phase block:\n%s", plainRules)
	}
	at := -1
	for _, phase := range phases {
		i := strings.Index(plainRules, phase)
		if i < 0 {
			t.Fatalf("plain_rules.md is missing %q:\n%s", phase, plainRules)
		}
		if i < at {
			t.Errorf("%q comes out of order in plain_rules.md", phase)
		}
		at = i
		for name, prompt := range map[string]string{
			"Prompt": Prompt(),
		} {
			if !strings.Contains(prompt, phase) {
				t.Errorf("%s does not carry %q", name, phase)
			}
		}
	}
}

// TestDirectivePointsAtSkill verifies the standing style stays lean: it names
// the plain-language skill and tells the model to load it, rather than
// restating the rules. The rule body lives in one copy (plain_rules.md),
// carried by the skill and the background pass, so the directive must not
// duplicate it.
func TestDirectivePointsAtSkill(t *testing.T) {
	d := Directive()
	if !strings.Contains(d, "plain-language skill") {
		t.Errorf("directive does not name the plain-language skill:\n%s", d)
	}
	if !strings.Contains(d, "Load") {
		t.Errorf("directive does not tell the model to load the skill:\n%s", d)
	}
	for _, rule := range []string{"Cite your sources", "meet their goals?", "Plain language means an average reader"} {
		if strings.Contains(d, rule) {
			t.Errorf("directive restates the rule body (%q); it should point at the skill instead:\n%s", rule, d)
		}
	}
}

// TestInteractiveRunsPassesOnFile checks the skill's interactive suffix tells
// the model to run its passes on a scratch file and reread it after each pass,
// so the loop rule works on the real text, not the model's memory of it.
// The background pass must stay one request, so this instruction lives only in
// the interactive suffix and never in the shared rule body.
func TestInteractiveRunsPassesOnFile(t *testing.T) {
	p := Prompt()
	for _, want := range []string{"scratch file", "reread the file after every pass"} {
		if !strings.Contains(p, want) {
			t.Errorf("skill prompt missing %q:\n%s", want, p)
		}
	}
}

// TestInteractiveSetsWorkflowAndLengthRule checks the skill carries the workflow
// clauses it needs: the length cutoff that keeps short replies out of a file,
// what a pass is, that the draft is not one, the gate before the answer, and the
// answer format. Without the definition, two line fixes pass for a pass. Without
// the cutoff, short replies pay for a file they do not need. It sets no count of
// passes: the tradeoff test ends the loop.
func TestInteractiveSetsWorkflowAndLengthRule(t *testing.T) {
	p := Prompt()
	for _, want := range []string{
		"A pass is one full read",
		"the draft doesn't count as one",
		"Before you answer, check",
		"straight fix means one more pass",
		"about 100 words",
		"Keep the file",
		"copied from the file",
	} {
		if !strings.Contains(p, want) {
			t.Errorf("skill prompt missing %q:\n%s", want, p)
		}
	}
}

// TestReplyReminderIsAPointer checks the reminder states the aim, names the
// skill, and asks for silence, without restating a single rule. The rules live
// in one place (plain_rules.md, served through Prompt), so a copy here would
// drift from them and would be paid for on every request. The aim stays because
// a model that never loads the skill still has to know what the reply should
// read like, and the silence guard stays because nothing else says it.
//
// Two clauses carry the turn-end condition and are checked by their effect, not
// by a rule: the case that lets the model wait on the user ("only the user can
// give"), and the line that keeps length off the work ("not the turn"). Without
// the first, the model cannot ask; without the second, "short" reads as
// "finish soon", which is how session 1960 answered after two tool calls.
//
// The loop and the file are named on purpose, and their cutoffs are not: "pass
// after pass" and "always keep your draft" stop a model that skims its own
// draft, and the numbers behind both stay in plain_rules.md so they cannot
// drift. That is why "scratch file" is no longer on the banned list below. The
// link clause is a nudge, not a rule: it names three things a reply points at
// and leaves the form to the skill.
func TestReplyReminderIsAPointer(t *testing.T) {
	for _, want := range []string{SkillName, "short", "Don't mention", "only the user can answer", "not a short turn", "pass after pass", "scratch file", "check_plain_language", "Link the files"} {
		if !strings.Contains(ReplyReminder, want) {
			t.Errorf("ReplyReminder missing %q: %s", want, ReplyReminder)
		}
	}
	for _, banned := range []string{
		"100 words",
		"pass is one full read",
		"trades one quality for another",
		"understandability first",
	} {
		if strings.Contains(ReplyReminder, banned) {
			t.Errorf("ReplyReminder restates a rule (%q): %s", banned, ReplyReminder)
		}
	}
}

// TestSkillCarriesTheRules checks the skill still answers what the reminder used
// to answer: how long the text can run before it needs a file, what counts as a
// pass, and when the loop ends. With the reminder cut to a pointer, the skill is
// the only surface that can carry them.
func TestSkillCarriesTheRules(t *testing.T) {
	for _, want := range []string{
		"scratch file",
		"about 100 words",
		"a pass is one full read",
		"trades one quality for another",
		"understandability first",
		"more concise",
	} {
		if !strings.Contains(strings.ToLower(Prompt()), want) {
			t.Errorf("skill missing %q", want)
		}
	}
}

// TestPromptSetsNoPassCount checks neither surface sets a number of passes. A
// count keyed to length spends the same passes on a short reply as on a long
// one, and a text that reads well after two passes paid for four. The stop test
// (stopRule) ends the loop instead, so a phrase like "four passes" here means a
// schedule has crept back in.
func TestPromptSetsNoPassCount(t *testing.T) {
	numbers := []string{"two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"}
	for name, text := range map[string]string{
		"skill":    Prompt(),
		"reminder": ReplyReminder,
	} {
		lower := strings.ToLower(text)
		for _, n := range numbers {
			if strings.Contains(lower, n+" passes") {
				t.Errorf("%s sets a pass count (%q):\n%s", name, n+" passes", text)
			}
		}
	}
}

// TestLoopRuleInRulesBody checks the rule to work through every rule, one at a
// time, in a loop until the text is thoroughly plain lives in the shared rule
// body (plain_rules.md), so the skill and the background pass both carry it
// from one copy.
func TestLoopRuleInRulesBody(t *testing.T) {
	if !strings.Contains(plainRules, "loop") {
		t.Fatalf("plain_rules.md is missing the loop rule:\n%s", plainRules)
	}
	if !strings.Contains(Prompt(), "loop") {
		t.Errorf("the plain-language skill does not carry the loop rule:\n%s", Prompt())
	}
}

// TestViolationsFirstRuleInRulesBody checks each pass finds its violations
// before it fixes them. A writer who fixes as it reads stops looking for what
// the next rule would catch, and the item it meant to come back to is the one
// that slips through. The rule lives in the shared body so the skill and the
// background pass both carry it. Only the fix is written: the fault costs words
// the reader never sees, so the skill says the scorecard holds what changed.
func TestViolationsFirstRuleInRulesBody(t *testing.T) {
	const rule = "Run every pass in two steps: find, then fix"
	if !strings.Contains(plainRules, rule) {
		t.Fatalf("plain_rules.md is missing the find-then-fix rule:\n%s", plainRules)
	}
	for name, prompt := range map[string]string{"Prompt": Prompt()} {
		if !strings.Contains(prompt, rule) {
			t.Errorf("%s does not carry the find-then-fix rule", name)
		}
	}
	if !strings.Contains(Prompt(), "The scorecard records the fixes, not the faults") {
		t.Errorf("skill does not say only the fixes are written:\n%s", Prompt())
	}
	for name, text := range map[string]string{
		"plain_rules.md": plainRules,
		"skill":          Prompt(),
	} {
		if strings.Contains(text, "write each violation") || strings.Contains(text, "write the list") {
			t.Errorf("%s still asks the writer to write the violations down", name)
		}
	}
}

// TestBrevityRuleInRulesBody checks the brevity tiebreaker — prefer fewer
// words unless more words add clarity — lives in the shared rule body
// (plain_rules.md), so the skill and the background pass both carry it from one
// copy. The standing directive points at the skill rather than carrying the
// rules, so it is not checked here.
func TestBrevityRuleInRulesBody(t *testing.T) {
	if !strings.Contains(plainRules, "Prefer fewer words") {
		t.Fatalf("plain_rules.md is missing the brevity rule:\n%s", plainRules)
	}
	for name, prompt := range map[string]string{
		"Prompt": Prompt(),
	} {
		if !strings.Contains(prompt, "Prefer fewer words") {
			t.Errorf("%s does not carry the brevity rule", name)
		}
	}
}

// TestReviewRulesInRulesBody checks the four rules a code review turned up live
// in the shared rule body (plain_rules.md), so the skill and the background pass
// both carry them: open with the facts rather than an image of them, name the
// actor in a risk, lead with the top ask, and count hard words like long words.
// Each one sharpens a rule already in the file at a wider scope, which is why
// they sit inside those sections rather than in a section of their own.
func TestReviewRulesInRulesBody(t *testing.T) {
	rules := []string{
		"Open with the facts",
		"Name the actor in a risk",
		"Lead with the one thing you most want done",
		"Count hard words like long words",
	}
	for _, want := range rules {
		if !strings.Contains(plainRules, want) {
			t.Errorf("plain_rules.md is missing %q:\n%s", want, plainRules)
		}
		if !strings.Contains(Prompt(), want) {
			t.Errorf("the plain-language skill does not carry %q", want)
		}
	}
}

// TestRulesRunLargestConcernFirst checks the rule body reads biggest to
// smallest: the sections start with the main point and end with the check, and the
// preserve rule sits ahead of the sections so the model meets its hardest
// constraint before it starts editing. A reorder is the point of the file, so a
// silent reshuffle should fail here rather than only in a reply.
func TestRulesRunLargestConcernFirst(t *testing.T) {
	sections := []string{
		"## Lead with the main point",
		"## Write a list or a colon",
		"## Write clear sentences",
		"## Choose the plain word",
		"## Link the source where it backs the text",
		"## Use bold sparingly",
		"## Design the page for reading",
		"## Avoid AI-speak",
		"## Check your work",
	}
	last := 0
	for _, s := range sections {
		i := strings.Index(plainRules, s)
		if i < 0 {
			t.Fatalf("plain_rules.md is missing the %q section:\n%s", s, plainRules)
		}
		if i < last {
			t.Errorf("section %q runs before the section above it; sections must run largest concern first", s)
		}
		last = i
	}
	preserve := strings.Index(plainRules, "Preserve the message")
	if preserve < 0 {
		t.Fatalf("plain_rules.md is missing the preserve rule:\n%s", plainRules)
	}
	if preserve > strings.Index(plainRules, "## Lead with the main point") {
		t.Errorf("the preserve rule trails the section rules; it must sit in the steering block at the top")
	}
}

// TestNegationRulesInRulesBody checks the negation rules live in the shared rule
// body (plain_rules.md), so the skill and the background pass both carry them
// from one copy: flag every sentence that says what something is not, rewrite it
// in the positive, and reread the text for negation words before finishing. A
// "not X but Y" sentence reads smoothly and survives a reread, which is why the
// sweep is mechanical rather than left to the read.
func TestNegationRulesInRulesBody(t *testing.T) {
	for _, want := range []string{
		"Flag every sentence that says what something is not",
		"Run a keyword sweep",
	} {
		if !strings.Contains(plainRules, want) {
			t.Fatalf("plain_rules.md is missing %q:\n%s", want, plainRules)
		}
		for name, prompt := range map[string]string{
			"Prompt": Prompt(),
		} {
			if !strings.Contains(prompt, want) {
				t.Errorf("%s does not carry %q", name, want)
			}
		}
	}
}

// TestColonAndPronounRulesInRulesBody checks the newest rules live in the shared
// rule body, so the skill and the background pass carry them from one copy: a
// colon has to announce what follows, the items it introduces have to be the same
// kind, a pronoun has to have a noun to point at, a comparison has to name what
// it compares against, and a label with a colon has to become a sentence.
//
// The anchors are short concept words, not full sentences. The rules get
// reworded as they get sharper, and a test that pins a sentence fails on every
// edit that improves the file. Pin a phrase here only when the exact words carry
// the rule and a rewrite would lose it.
func TestColonAndPronounRulesInRulesBody(t *testing.T) {
	for _, want := range []string{
		"colon",
		"same kind",
		"pronoun",
		"compare against",
		"label",
	} {
		if !strings.Contains(strings.ToLower(plainRules), want) {
			t.Fatalf("plain_rules.md no longer covers %q:\n%s", want, plainRules)
		}
		for name, prompt := range map[string]string{
			"Prompt": Prompt(),
		} {
			if !strings.Contains(strings.ToLower(prompt), want) {
				t.Errorf("%s does not carry %q", name, want)
			}
		}
	}
}

// TestMetaphorRulesInRulesBody checks the metaphor rules live in the shared
// rule body (plain_rules.md), so the skill and the background pass both carry
// them from one copy: replace a metaphor with the fact it stands for, and run
// a metaphor sweep before finishing. A metaphor reads smoothly and survives a
// reread, which is why the sweep is mechanical rather than left to the read.
func TestMetaphorRulesInRulesBody(t *testing.T) {
	for _, want := range []string{
		"Replace a metaphor with the fact it stands for",
		"Replace an idiom with the words it means",
		"Run a metaphor sweep",
	} {
		if !strings.Contains(plainRules, want) {
			t.Fatalf("plain_rules.md is missing %q:\n%s", want, plainRules)
		}
		for name, prompt := range map[string]string{
			"Prompt": Prompt(),
		} {
			if !strings.Contains(prompt, want) {
				t.Errorf("%s does not carry %q", name, want)
			}
		}
	}
}

// TestScorecardRuleInRulesBody checks the scorecard step lives in the shared
// rule body, next to the loop rule it makes checkable: a writer that has to
// quote what is left cannot call a text done on a hunch. The step names no
// output format, because the skill keeps its scorecard in the scratch file and
// the background pass must stay silent.
func TestScorecardRuleInRulesBody(t *testing.T) {
	const want = "score the sections above in turn"
	if !strings.Contains(plainRules, want) {
		t.Fatalf("plain_rules.md is missing the scorecard step:\n%s", plainRules)
	}
	for name, prompt := range map[string]string{
		"Prompt": Prompt(),
	} {
		if !strings.Contains(prompt, want) {
			t.Errorf("%s does not carry the scorecard step", name)
		}
	}
}

// TestChangeStateRuleInRulesBody checks the change-state rule reaches the shared
// body and both prompts. A text about a change that names neither state leaves
// the reader to guess whether a sentence describes the old behaviour or the new
// one, and tense alone does not settle it.
func TestChangeStateRuleInRulesBody(t *testing.T) {
	const want = "name the two states"
	if !strings.Contains(plainRules, want) {
		t.Fatalf("plain_rules.md is missing the change-state rule:\n%s", plainRules)
	}
	for name, prompt := range map[string]string{
		"Prompt": Prompt(),
	} {
		if !strings.Contains(prompt, want) {
			t.Errorf("%s does not carry the change-state rule", name)
		}
	}
}

// TestConcisenessPushInRulesBody checks the cut step lives in the shared rule
// body next to the loop rule it rides on: one reread per scope that looks only
// for words to cut. It is pinned because the loop alone lets a model read for
// clarity and never for length, and because the step has to stay one pass per
// scope rather than a loop of its own, which would keep trimming a text that
// already reads well.
func TestConcisenessPushInRulesBody(t *testing.T) {
	for _, want := range []string{
		"conciseness push",
		"one pass per scope",
	} {
		if !strings.Contains(strings.ToLower(plainRules), want) {
			t.Fatalf("plain_rules.md is missing %q:\n%s", want, plainRules)
		}
		for name, prompt := range map[string]string{
			"Prompt": Prompt(),
		} {
			if !strings.Contains(strings.ToLower(prompt), want) {
				t.Errorf("%s does not carry %q", name, want)
			}
		}
	}
}

// TestCheckPlainLanguageRuleInRulesBody checks the rule that a local file is a
// code span and a repo file is a GitHub permalink, plus the pointer to the
// check_plain_language tool, live in the shared rule body. The link checker and
// the rule text must agree, so the test pins both phrases.
func TestCheckPlainLanguageRuleInRulesBody(t *testing.T) {
	for _, want := range []string{
		"GitHub permalink",
		"code span, not a link",
		"check_plain_language",
	} {
		if !strings.Contains(plainRules, want) {
			t.Fatalf("plain_rules.md is missing %q:\n%s", want, plainRules)
		}
		if !strings.Contains(Prompt(), want) {
			t.Errorf("Prompt does not carry %q", want)
		}
	}
}

// TestGuideChoicesInRulesBody checks the choices made where the guides disagree
// live in the shared rule body: question headings last, five-sentence
// paragraphs, no optional plural in parentheses, "can" for an optional choice,
// the passive outcome condition, user needs, page fields, tone, and link
// placement. Each phrase checks a choice that a later edit could quietly undo.
func TestGuideChoicesInRulesBody(t *testing.T) {
	for _, want := range []string{
		"Prefer a statement, then a verb phrase, then a question",
		"a paragraph to five sentences",
		"Do not use parentheses for an optional plural",
		"can for a choice",
		"outcome matters more than the agent",
		"Find the reader's need before you start",
		"Write page titles, summaries, and change notes",
		"Set the tone",
		"Put a link in the body text where it helps the reader",
	} {
		if !strings.Contains(plainRules, want) {
			t.Fatalf("plain_rules.md is missing %q:\n%s", want, plainRules)
		}
		if !strings.Contains(Prompt(), want) {
			t.Errorf("Prompt does not carry %q", want)
		}
	}
}

// TestWritingCraftRulesInRulesBody checks five rules from On Writing Well in
// the shared rule body and Prompt(). They cover consistent tense, point of
// view, and tone, clichés, paragraph grouping, repeated adverbs, and sentence
// length.
func TestWritingCraftRulesInRulesBody(t *testing.T) {
	for _, want := range []string{
		"Keep one tense, point of view, and tone in a passage",
		"One idea can take several sentences",
		"Replace a cliché with the plain fact it describes",
		"remove adverbs that repeat it",
		"Vary the opening and length of sentences in a paragraph",
	} {
		if !strings.Contains(plainRules, want) {
			t.Fatalf("plain_rules.md is missing %q:\n%s", want, plainRules)
		}
		if !strings.Contains(Prompt(), want) {
			t.Errorf("Prompt does not carry %q", want)
		}
	}
}
