package humanize

import (
	"fmt"
	"regexp"
	"strings"
)

var (
	// ordinalDate matches a date with an ordinal suffix, such as "4th".
	ordinalDate = regexp.MustCompile(`(?i)\b\d{1,2}(?:st|nd|rd|th)\b`)
	// slashDate matches a numeric date with slashes, such as 12/22/2026.
	slashDate = regexp.MustCompile(`\b\d{1,2}/\d{1,2}/\d{2,4}\b`)
	// isoDate matches a YYYY-MM-DD date.
	isoDate = regexp.MustCompile(`\b\d{4}-\d{2}-\d{2}\b`)
	// negationWord matches the words the keyword sweep lists.
	negationWord = regexp.MustCompile(`(?i)\b(not|no|never|without|less|fewer)\b`)
	// runIn matches a list item that opens with a short label and a colon,
	// such as "**Backups:** run nightly" or "Retention: 30 days".
	runIn = regexp.MustCompile(`^\s*(?:[-*+]|\d+[.)])\s+(?:\*\*[^*\n]+:\*\*|\*\*[^*\n]+\*\*:|[A-Z][A-Za-z0-9-]*(?:\s[A-Za-z0-9-]+)?:)\s`)
	// sentenceStartWord captures the first word of a sentence, skipping
	// leading quotes or punctuation.
	sentenceStartWord = regexp.MustCompile(`^[^A-Za-z0-9]*([A-Za-z][A-Za-z'-]*)`)
	// monthName matches a month name, so an ordinal counts as a date only when
	// the line names a month.
	monthName = regexp.MustCompile(`(?i)\b(january|february|march|april|may|june|july|august|september|october|november|december)\b`)
)

// checkFocus lists places the model should read again. These are judgment
// calls, not errors: a short colon lead-in, a negation word, a watch word that
// can be a metaphor, an idiom, or a vague name, a run-in label, a numeric date,
// or a paragraph whose sentences open the same way.
func checkFocus(clean []string, fenced []bool) []Finding {
	var out []Finding
	for i, line := range clean {
		if fenced[i] || strings.TrimSpace(line) == "" {
			continue
		}
		t := strings.TrimSpace(line)
		if strings.HasPrefix(t, "#") || strings.HasPrefix(t, "|") {
			continue
		}
		lineNo := i + 1
		if !labelItem(line) {
			if msg := bareLabelColon(t); msg != "" {
				out = append(out, Finding{Line: lineNo, Message: msg})
			}
		}
		seen := map[string]bool{}
		for _, w := range negationWord.FindAllString(strings.ToLower(line), -1) {
			if seen[w] {
				continue
			}
			seen[w] = true
			out = append(out, Finding{Line: lineNo, Message: fmt.Sprintf("negation word %q: check the sentence says what is true", w)})
		}
		// watchMatchers finds words and phrases that can be a metaphor or an
		// idiom. A hit is a check, not a fix: the word can also be an ordinary
		// word.
		for _, m := range watchMatchers {
			if !seen[m.rule.Phrase] && m.re.MatchString(line) {
				seen[m.rule.Phrase] = true
				out = append(out, Finding{Line: lineNo, Message: fmt.Sprintf("watch word %q: can mean %q; check whether it is a metaphor or an idiom, or whether a more specific term fits", m.rule.Phrase, m.rule.Say)})
			}
		}
		if m := ordinalDate.FindString(line); m != "" && monthName.MatchString(line) {
			out = append(out, Finding{Line: lineNo, Message: fmt.Sprintf("ordinal date %q; write 4 June 2017 or June 4, 2017", m)})
		}
		if m := slashDate.FindString(line); m != "" {
			out = append(out, Finding{Line: lineNo, Message: fmt.Sprintf("numeric date %q; write the date in words in a sentence", m)})
		}
		if m := isoDate.FindString(line); m != "" {
			out = append(out, Finding{Line: lineNo, Message: fmt.Sprintf("ISO date %q; write the date in words unless it is in a table, log line, file name, or a value the reader copies", m)})
		}
	}
	out = append(out, checkRunIn(clean, fenced)...)
	out = append(out, checkOpenings(clean, fenced)...)
	return out
}

// labelItem reports whether a list item opens with a short label and a colon,
// as in "**Backups:** run nightly".
func labelItem(line string) bool {
	return runIn.MatchString(line)
}

// sentenceItem reports whether a list item reads as a sentence. Its text ends
// with a full stop, a question mark, or an exclamation mark.
func sentenceItem(line string) bool {
	t := strings.TrimSpace(line)
	t = strings.TrimRight(t, "\"'\u201d\u2019")
	return strings.HasSuffix(t, ".") || strings.HasSuffix(t, "?") || strings.HasSuffix(t, "!")
}

// checkRunIn flags a run-in label only when its list mixes labels with
// sentences. The rules allow the label style when every item is a label and a
// description. A list that holds only labels passes.
func checkRunIn(clean []string, fenced []bool) []Finding {
	var out []Finding
	i := 0
	for i < len(clean) {
		if fenced[i] || !listItem.MatchString(clean[i]) {
			i++
			continue
		}
		j := i
		labels, sentences := 0, 0
		for j < len(clean) && !fenced[j] && listItem.MatchString(clean[j]) {
			switch {
			case runIn.MatchString(clean[j]):
				labels++
			case sentenceItem(clean[j]):
				sentences++
			}
			j++
		}
		if labels > 0 && sentences > 0 {
			for k := i; k < j; k++ {
				if runIn.MatchString(clean[k]) {
					out = append(out, Finding{Line: k + 1, Message: "run-in label; check the list uses one punctuation style and starts the description lowercase after a colon"})
				}
			}
		}
		i = j
	}
	return out
}

// bareLabelColon flags a colon after a lead-in of two words or less, the shape
// of a bare label such as "Note:". The model decides whether it is a label to
// rewrite or one of the allowed forms.
func bareLabelColon(line string) string {
	for i := 0; i < len(line); i++ {
		if line[i] != ':' {
			continue
		}
		if i > 0 && i+1 < len(line) && isDigit(line[i-1]) && isDigit(line[i+1]) {
			continue
		}
		lead := line[:i]
		if j := strings.LastIndexAny(lead, ".!?"); j >= 0 {
			lead = lead[j+1:]
		}
		lead = strings.TrimSpace(stripMarkup(lead))
		if len(strings.Fields(lead)) <= 2 {
			return fmt.Sprintf("colon after a short lead-in %q; check that the words before it read as a sentence", lead)
		}
		return ""
	}
	return ""
}

// checkOpenings flags a prose paragraph where three or more sentences open
// with the same word. Inside a list this is allowed, so list blocks are
// skipped.
func checkOpenings(clean []string, fenced []bool) []Finding {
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
			counts := map[string]int{}
			var order []string
			for _, s := range splitSentences(strings.Join(block, " ")) {
				m := sentenceStartWord.FindStringSubmatch(s)
				if m == nil {
					continue
				}
				w := strings.ToLower(m[1])
				if counts[w] == 0 {
					order = append(order, w)
				}
				counts[w]++
			}
			for _, w := range order {
				if counts[w] >= 3 {
					out = append(out, Finding{Line: i + 1, Message: fmt.Sprintf("%d sentences open with %q; vary the openings", counts[w], w)})
				}
			}
		}
		i = j
	}
	return out
}

// stripMarkup removes the inline markdown markers that do not change a word
// count: emphasis stars, underscores, and backticks.
func stripMarkup(s string) string {
	return strings.Map(func(r rune) rune {
		switch r {
		case '*', '_', '`':
			return -1
		}
		return r
	}, s)
}

func isDigit(b byte) bool { return b >= '0' && b <= '9' }
