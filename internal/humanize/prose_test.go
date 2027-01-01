package humanize

import (
	"strings"
	"testing"
)

// TestCheckProseCounts covers the count and word checks: em dash, sentence and
// paragraph length, list nesting, "e.g.", "and/or", semicolon, AI-speak words,
// and the word table. A case with want "" expects no finding at all.
func TestCheckProseCounts(t *testing.T) {
	cases := []struct {
		name string
		text string
		want string
	}{
		{"second em dash", "alpha — beta.\ngamma — delta.\n", "second em dash"},
		{"one em dash ok", "alpha — beta.\n", ""},
		{"long sentence", strings.Repeat("fox ", 21) + "finish.", "sentence has 22 words"},
		{"short sentence ok", "alpha beta gamma.", ""},
		{
			"long paragraph",
			"alpha beta. gamma delta. epsilon zeta. eta theta. iota kappa. lambda mu. nu xi.",
			"paragraph has 7 sentences",
		},
		{"nested list", "- alpha\n  - beta\n    - gamma\n", "list nested three deep"},
		{"two level list ok", "- alpha\n  - beta\n", ""},
		{"eg", "bring tools, e.g. a fox.", `in place of "e.g."`},
		{"ie", "the box, i.e. alpha.", `in place of "i.e."`},
		{"and or", "send mail and/or text.", `"and/or"`},
		{"word table metaphor", "what falls out of the rule.", `wordy phrase "falls out of": say "follows from"`},
		{"semicolon", "alpha beta; gamma delta.", "semicolon"},
		{"ai speak", "we leverage the fox.", `AI-speak word "leverage"`},
		{"word table", "in order to finish, utilize the fox.", `wordy phrase "in order to": say "to"`},
		{"word table second row", "utilize the fox.", `wordy phrase "utilize": say "use"`},
		{"word table at once", "run both tests at once.", `wordy phrase "at once": say "at the same time, immediately"`},
		{"code is skipped", "use `utilize` and `in order to` here.", ""},
		{"such as ok", "bring tools such as a fox.", ""},
		{"said ok", "you said the fox ran.", ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := Check(c.text)
			if c.want == "" {
				if len(got) != 0 {
					t.Fatalf("Check(%q) = %+v, want no findings", c.text, got)
				}
				return
			}
			if !hasFinding(got, c.want) {
				t.Errorf("Check(%q) = %+v, want a finding containing %q", c.text, got, c.want)
			}
		})
	}
}

// TestWordTableSuggestionsNotBanned checks that no suggestion in the word
// table is itself a phrase the table bans. A banned suggestion would send the
// model to a second finding, so a fix could never pass the check.
func TestWordTableSuggestionsNotBanned(t *testing.T) {
	banned := map[string]bool{}
	for _, r := range wordRules {
		banned[r.Phrase] = true
	}
	for _, r := range wordRules {
		for _, part := range strings.Split(r.Say, ",") {
			if p := strings.ToLower(strings.TrimSpace(part)); banned[p] {
				t.Errorf("word rule %q says %q, which the table also bans", r.Phrase, p)
			}
		}
	}
}

// TestWordTableParsed checks the embedded markdown tables are read: enough rows,
// variants split, bold stripped, and the transition table present.
func TestWordTableParsed(t *testing.T) {
	if len(wordRules) < 200 {
		t.Fatalf("wordRules = %d rows, want the full word table", len(wordRules))
	}
	byPhrase := map[string]string{}
	for _, r := range wordRules {
		byPhrase[r.Phrase] = r.Say
	}
	for phrase, want := range map[string]string{
		"in order to": "to",
		"utilize":     "use",
		"utilization": "use",
		"assistance":  "help",
		"addressees":  "you",
		"at once":     "at the same time, immediately",
	} {
		if got := byPhrase[phrase]; got != want {
			t.Errorf("word rule %q = %q, want %q", phrase, got, want)
		}
	}
	if got := transitionWords["Contrasting"]; len(got) == 0 || got[0] != "but" {
		t.Errorf("transitionWords[Contrasting] = %v, want a list starting with but", got)
	}
	if len(transitionWords) < 7 {
		t.Errorf("transitionWords has %d jobs, want 7", len(transitionWords))
	}
	watchByWord := map[string]string{}
	for _, r := range watchRules {
		watchByWord[r.Phrase] = r.Say
	}
	for word, want := range map[string]string{
		"goes":               "is removed",
		"clears":             "fixes",
		"carries":            "has, holds",
		"right move":         "good idea, works",
		"at the last minute": "just before",
		"higher up":          "at a higher temperature",
		"stopping point":     "least, smallest",
		"earn":               "is worth, adds something",
		"floor":              "lowest amount, lowest point",
		"lands":              "arrives",
		"shave":              "cut",
		"shape":              "structure, design",
		"pin":                "fix",
		"drift":              "differs",
		"bottom line":        "main point",
		"park":               "set aside",
		"leak":               "gets out",
		"wrap":               "finish",
		"stuck":              "blocked",
		"sweep":              "scan",
		"ceiling":            "limit",
		"plumbing":           "the internal parts",
		"end up":             "become",
		"bite":               "cause trouble",
		"churn":              "repeat work",
		"in flight":          "running",
		"from scratch":       "from the start",
		"at a glance":        "quickly",
		"in a row":           "one after another",
		"on the table":       "offered",
		"rule of thumb":      "general rule",
		"comes down to":      "depends on",
		"dig deeper":         "look closer",
		"out of the box":     "by default",
		"under the hood":     "inside",
		"long tail":          "the rare cases",
		"deep dive":          "a close look",
		"groundwork":         "preparation",
		"in the wild":        "in real use",
		"on the same page":   "agree",
		"hook":               "a callback",
		"cascade":            "spreads to related rows",
		"buffer":             "a holding area",
		"happy path":         "the normal case",
		"hot path":           "the common path",
		"balloon":            "a test instance, grows",
		"row":                "the thing it holds",
		"buys":               "gets, gives",
	} {
		if got := watchByWord[word]; got != want {
			t.Errorf("watch rule %q = %q, want %q", word, got, want)
		}
	}
}

// hasFinding reports whether any finding message contains want.
func hasFinding(fs []Finding, want string) bool {
	for _, f := range fs {
		if strings.Contains(f.Message, want) {
			return true
		}
	}
	return false
}
