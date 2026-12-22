package humanize

import (
	"strings"
	"testing"
)

// TestCheckFindsLinkProblems covers the three link shapes the checker flags:
// an asset path with a host on it, a link to a file on disk, and a file link on
// the Porter host. It also checks that valid links and code are left alone.
func TestCheckFindsLinkProblems(t *testing.T) {
	cases := []struct {
		name string
		text string
		want string // substring of the single finding; "" means no finding
	}{
		{
			name: "asset link with host",
			text: "![pic](https://porter.run/assets/sessions/s1/a1/pic.png)",
			want: "/assets/sessions/s1/a1/pic.png",
		},
		{
			name: "asset link with other host",
			text: "see [file](https://example.com/assets/sessions/s1/a1/f.txt)",
			want: "use the path alone: /assets/sessions/s1/a1/f.txt",
		},
		{
			name: "absolute local path",
			text: "[handoff-refactoring-cleanups.md](/Users/marknguyen/Castle_Work/handoff-refactoring-cleanups.md)",
			want: "code span `handoff-refactoring-cleanups.md`",
		},
		{
			name: "home path",
			text: "[notes](~/notes/todo.md)",
			want: "not a full URL",
		},
		{
			name: "windows drive path",
			text: `[win](C:\Users\me\notes.md)`,
			want: "not a full URL",
		},
		{
			name: "porter host file link",
			text: "[rules](https://porter.href.cat/porter/internal/humanize/plain_rules.md#L123)",
			want: "Porter host",
		},
		{
			name: "porter host local path",
			text: "[h](https://porter.href.cat/Users/me/notes.md)",
			want: "link /Users/me/notes.md is not a full URL",
		},
		{
			name: "reference definition",
			text: "[id]: /Users/me/notes.md\n\nuse [id]",
			want: "not a full URL",
		},
		{
			name: "valid asset path",
			text: "![pic](/assets/sessions/s1/a1/pic.png)",
			want: "",
		},
		{
			name: "valid github link",
			text: "[rules](https://github.com/nguyenmp/porter/blob/f3496f6a4bc65e0579693c5bbaa5e8e2c143b852/internal/humanize/plain_rules.md#L123)",
			want: "",
		},
		{
			name: "anchor link",
			text: "[section](#write-a-list)",
			want: "",
		},
		{
			name: "mail link",
			text: "[us](mailto:hi@example.com)",
			want: "",
		},
		{
			name: "path in a code span",
			text: "write `[h](/Users/me/notes.md)` in code",
			want: "",
		},
		{
			name: "path in a fenced block",
			text: "```md\n[h](/Users/me/notes.md)\n![pic](https://porter.run/assets/sessions/s1/a1/p.png)\n```",
			want: "",
		},
		{
			name: "porter session page link",
			text: "[session](https://porter.href.cat/sessions/abc123)",
			want: "",
		},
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
			if len(got) != 1 {
				t.Fatalf("Check(%q) = %+v, want one finding", c.text, got)
			}
			if !strings.Contains(got[0].Message, c.want) {
				t.Errorf("finding = %q, want substring %q", got[0].Message, c.want)
			}
		})
	}
}

// TestCheckReportsLineNumbers checks the finding names the line it sits on.
func TestCheckReportsLineNumbers(t *testing.T) {
	text := "first line\nsecond line\n\nbad [link](/Users/me/notes.md) here\n"
	got := Check(text)
	if len(got) != 1 {
		t.Fatalf("Check = %+v, want one finding", got)
	}
	if got[0].Line != 4 {
		t.Errorf("Line = %d, want 4", got[0].Line)
	}
}
