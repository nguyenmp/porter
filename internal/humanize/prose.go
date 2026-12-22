package humanize

import (
	"fmt"
	"regexp"
	"strings"
)

var (
	// linkText matches a markdown link or image, capturing only its text, so a
	// link destination is not scanned as prose.
	linkText = regexp.MustCompile(`!?\[([^\]\n]*)\]\([^)\n]*\)`)
	// refDefLine matches a reference link definition line, which has no prose.
	refDefLine = regexp.MustCompile(`^[ \t]*\[[^\]\n]+\]:.*$`)
	// bareURL matches a bare URL, so its dots and slashes do not split sentences
	// or add words.
	bareURL = regexp.MustCompile(`https?://\S+`)
	// egIE matches "e.g." and "i.e.".
	egIE = regexp.MustCompile(`(?i)\b(e\.g\.|i\.e\.)`)
	// andOr matches "and/or".
	andOr = regexp.MustCompile(`(?i)\band/or\b`)
	// sentenceEnd matches a sentence's final punctuation and the space after it.
	sentenceEnd = regexp.MustCompile(`[.!?]+(?:\s+|$)`)
	// listItem matches a markdown list item and captures its leading indent.
	listItem = regexp.MustCompile(`^(\s*)(?:[-*+]|\d+[.)])\s+`)
)

// aiSpeakWords are the machine-writing tells from the "Avoid AI-speak" rule,
// each with the plain word the rule suggests.
var aiSpeakWords = []struct {
	word string
	say  string
}{
	{"delve", "dig into"},
	{"tapestry", "cut it"},
	{"landscape", "area"},
	{"robust", "strong"},
	{"leverage", "use"},
	{"underscore", "show"},
	{"pivotal", "key"},
	{"foster", "help"},
	{"navigate", "get through"},
	{"testament", "proof"},
	{"seamless", "cut it"},
	{"myriad", "cut it"},
}

// aiSpeakMatchers pairs each AI-speak word with its regex.
var aiSpeakMatchers = func() []struct {
	re        *regexp.Regexp
	word, say string
} {
	var out []struct {
		re        *regexp.Regexp
		word, say string
	}
	for _, w := range aiSpeakWords {
		pat := wordBoundaryPattern(w.word)
		if pat == "" {
			continue
		}
		re, err := regexp.Compile(pat)
		if err != nil {
			continue
		}
		out = append(out, struct {
			re        *regexp.Regexp
			word, say string
		}{re, w.word, w.say})
	}
	return out
}()

// checkProse runs the count, word, and structure checks over the text.
func checkProse(lines []string, fenced []bool) []Finding {
	var out []Finding
	clean := make([]string, len(lines))
	for i, line := range lines {
		if fenced[i] {
			continue
		}
		clean[i] = cleanLine(line)
	}

	// One em dash at most in a piece.
	emDashes := 0
	for i, line := range clean {
		if line == "" {
			continue
		}
		before := emDashes
		emDashes += strings.Count(line, "—")
		if before < 2 && emDashes >= 2 {
			out = append(out, Finding{Line: i + 1, Message: "second em dash; use at most one em dash in a piece"})
		}
	}

	// Word and punctuation checks, line by line.
	for i, line := range clean {
		if strings.TrimSpace(line) == "" {
			continue
		}
		lineNo := i + 1
		if m := egIE.FindString(line); m != "" {
			if strings.EqualFold(m, "i.e.") {
				out = append(out, Finding{Line: lineNo, Message: `write "that is" in place of "i.e."`})
			} else {
				out = append(out, Finding{Line: lineNo, Message: `write "for example" or "such as" in place of "e.g."`})
			}
		}
		if andOr.MatchString(line) {
			out = append(out, Finding{Line: lineNo, Message: `replace "and/or" with "or", "either", or "both"`})
		}
		if strings.Contains(line, ";") {
			out = append(out, Finding{Line: lineNo, Message: "semicolon; write two sentences"})
		}
		for _, m := range aiSpeakMatchers {
			if m.re.MatchString(line) {
				out = append(out, Finding{Line: lineNo, Message: fmt.Sprintf("AI-speak word %q: say %q or cut it", m.word, m.say)})
			}
		}
		for _, m := range wordMatchers {
			if m.re.MatchString(line) {
				out = append(out, Finding{Line: lineNo, Message: fmt.Sprintf("wordy phrase %q: say %q", m.rule.Phrase, m.rule.Say)})
			}
		}
	}

	out = append(out, checkSentenceLength(clean)...)
	out = append(out, checkParagraphs(clean, fenced)...)
	out = append(out, checkListNesting(clean, fenced)...)
	out = append(out, checkFocus(clean, fenced)...)
	return out
}

// cleanLine removes code spans, link destinations, and URLs from a line, so
// the prose checks see only the words a reader reads.
func cleanLine(line string) string {
	line = codeSpan.ReplaceAllString(line, "")
	line = refDefLine.ReplaceAllString(line, "")
	line = linkText.ReplaceAllString(line, "$1")
	line = bareURL.ReplaceAllString(line, "link")
	return line
}

// checkSentenceLength flags any sentence over 20 words. A step should stay at
// 20 words and an explanation at 25, so the model decides which one it is.
func checkSentenceLength(clean []string) []Finding {
	var out []Finding
	for i, line := range clean {
		t := strings.TrimSpace(line)
		if t == "" || strings.HasPrefix(t, "#") || strings.HasPrefix(t, "|") || strings.HasPrefix(t, "---") {
			continue
		}
		t = strings.TrimPrefix(t, "> ")
		if m := listItem.FindStringSubmatch(t); m != nil {
			t = strings.TrimSpace(t[len(m[0]):])
		}
		for _, s := range splitSentences(t) {
			if n := len(strings.Fields(s)); n > 20 {
				out = append(out, Finding{Line: i + 1, Message: fmt.Sprintf("sentence has %d words; keep a step to 20 words and an explanation to 25", n)})
			}
		}
	}
	return out
}

// checkParagraphs flags a prose paragraph longer than six sentences.
func checkParagraphs(clean []string, fenced []bool) []Finding {
	var out []Finding
	i := 0
	for i < len(clean) {
		if fenced[i] || strings.TrimSpace(clean[i]) == "" {
			i++
			continue
		}
		j := i
		for j < len(clean) && !fenced[j] && strings.TrimSpace(clean[j]) != "" {
			j++
		}
		block := clean[i:j]
		if isProseBlock(block) {
			if n := len(splitSentences(strings.Join(block, " "))); n > 6 {
				out = append(out, Finding{Line: i + 1, Message: fmt.Sprintf("paragraph has %d sentences; keep a paragraph to six sentences", n)})
			}
		}
		i = j
	}
	return out
}

// isProseBlock reports whether a block of lines is a plain paragraph: no
// heading, table, list, or blockquote line in it.
func isProseBlock(block []string) bool {
	for _, l := range block {
		t := strings.TrimSpace(l)
		if strings.HasPrefix(t, "#") || strings.HasPrefix(t, "|") || strings.HasPrefix(t, ">") ||
			strings.HasPrefix(t, "---") || listItem.MatchString(t) {
			return false
		}
	}
	return true
}

// splitSentences splits a line at sentence-ending punctuation.
func splitSentences(s string) []string {
	var out []string
	last := 0
	for _, loc := range sentenceEnd.FindAllStringIndex(s, -1) {
		if part := strings.TrimSpace(s[last:loc[1]]); part != "" {
			out = append(out, part)
		}
		last = loc[1]
	}
	if tail := strings.TrimSpace(s[last:]); tail != "" {
		out = append(out, tail)
	}
	return out
}

// checkListNesting flags a list item at the third nesting level.
func checkListNesting(clean []string, fenced []bool) []Finding {
	var out []Finding
	var indents []int
	for i, line := range clean {
		if fenced[i] || strings.TrimSpace(line) == "" {
			continue
		}
		m := listItem.FindStringSubmatch(line)
		if m == nil {
			if !strings.HasPrefix(line, " ") && !strings.HasPrefix(line, "\t") {
				indents = nil
			}
			continue
		}
		indent := len(strings.ReplaceAll(m[1], "\t", "    "))
		for len(indents) > 0 && indent < indents[len(indents)-1] {
			indents = indents[:len(indents)-1]
		}
		if len(indents) == 0 || indent > indents[len(indents)-1] {
			indents = append(indents, indent)
		}
		if len(indents) >= 3 {
			out = append(out, Finding{Line: i + 1, Message: "list nested three deep; nest one level deep, or a second only where the items split"})
		}
	}
	return out
}
