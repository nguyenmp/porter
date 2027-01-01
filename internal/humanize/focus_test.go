package humanize

import "testing"

// TestCheckFocus covers the focus checks that list places to read again: a
// short colon lead-in, a negation word, a run-in label, a numeric date, and a
// paragraph whose sentences open the same way.
func TestCheckFocus(t *testing.T) {
	cases := []struct {
		name string
		text string
		want string
	}{
		{"short colon lead", "Note: this is a label.", "colon after a short lead-in"},
		{"long colon lead ok", "Take these steps: alpha beta.", ""},
		{"negation not", "we do not ship it.", `negation word "not"`},
		{"negation without", "we ship without tests.", `negation word "without"`},
		{"run-in label", "- **Backups:** run nightly\n- Restore the tape each week.\n", "run-in label"},
		{"label list ok", "- **Backups:** run nightly\n- **Retention:** 30 days\n", ""},
		{"ordinal date", "the date was 4th June.", "ordinal date"},
		{"street name 15th", "15th St and Mission St is closed.", ""},
		{"street name 3rd", "the line stops near 3rd and Marin.", ""},
		{"numeric date", "due on 12/22/2026.", "numeric date"},
		{"iso date", "filed 2026-12-22 for review.", "ISO date"},
		{"watch word goes", "the old check goes.", `watch word "goes": can mean "is removed"`},
		{"watch word clears", "this clears the finding.", `watch word "clears": can mean "fixes"`},
		{"watch word carries", "the token carries a sid.", `watch word "carries": can mean "has, holds"`},
		{"watch phrase right move", "dry-brining is the right move.", `watch word "right move": can mean "good idea, works"`},
		{"watch phrase last minute", "add oil at the last minute.", `watch word "at the last minute": can mean "just before"`},
		{"watch phrase higher up", "the meat gets tender higher up.", `watch word "higher up": can mean "at a higher temperature"`},
		{"watch phrase stopping point", "the safe stopping point is 165.", `watch word "stopping point": can mean "least, smallest"`},
		{"watch word earn", "each sentence must earn its place.", `watch word "earn": can mean "is worth, adds something"`},
		{"watch word floor", "stop at the floor.", `watch word "floor": can mean "lowest amount, lowest point"`},
		{"watch word lands", "the second lands.", `watch word "lands": can mean "arrives"`},
		{"watch word shave", "keeps shaving a text.", `watch word "shaving": can mean "cut"`},
		{"watch word row", "the row holds a grant.", `watch word "row": can mean "the thing it holds"`},
		{"watch word buys", "a small dose buys a short break.", `watch word "buys": can mean "gets, gives"`},
		{"watch word in code span ok", "the name `goes` is a label.", ""},
		{"repeated openings", "The fox ran. The owl slept. The bat flew.", `sentences open with "the"`},
		{"repeated openings in list ok", "- The fox ran\n- The owl slept\n- The bat flew\n", ""},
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
