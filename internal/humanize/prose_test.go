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
		{"code is skipped", "use `utilize` and `in order to` here.", ""},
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
		"stopping point":     "minimum",
		"earn":               "is worth, adds something",
		"floor":              "lowest amount, lowest point",
		"lands":              "arrives",
		"shave":              "cut",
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
