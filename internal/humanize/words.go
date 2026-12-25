package humanize

import (
	_ "embed"
	"regexp"
	"strings"
)

// plainWordsFile holds the word tables the checker reads: the "Do not say /
// Say" table, the watch-word table, and the transition-word table. They live
// outside plain_rules.md so the skill prompt stays short. The file is markdown
// so a reader can edit it.
//
//go:embed plain_words.md
var plainWordsFile string

// wordRule is one row of the word table or the watch-word table.
type wordRule struct {
	Phrase string // the wordy phrase or the watch word, lower-case
	Say    string // the plain word to use, or the plain sense the word can have
}

// wordMatcher pairs a table rule with the regex that finds its phrase.
type wordMatcher struct {
	re   *regexp.Regexp
	rule wordRule
}

var (
	wordRules       = parseWordTable(plainWordsFile)
	wordMatchers    = compileWordMatchers(wordRules)
	watchRules      = parseWatchTable(plainWordsFile)
	watchMatchers   = compileWordMatchers(watchRules)
	transitionWords = parseTransitionTable(plainWordsFile)
)

// parseWordTable reads the "Do not say | Say" rows from the markdown table.
// A row that lists variants, such as "assist, assistance", becomes one rule
// per variant.
func parseWordTable(md string) []wordRule {
	return parseRuleTable(md, "| Do not say | Say |")
}

// parseWatchTable reads the "Watch word | Can mean" rows from the markdown
// table. A row that lists variants, such as "go, goes, went", becomes one rule
// per variant, and a row can hold a phrase such as "right move". A watch word
// is not a word to replace: the checker prints a check, because the word can
// also be a plain word in another sentence.
func parseWatchTable(md string) []wordRule {
	return parseRuleTable(md, "| Watch word | Can mean |")
}

// parseRuleTable reads the two-column rule table whose header line is header.
func parseRuleTable(md, header string) []wordRule {
	var out []wordRule
	in := false
	for _, line := range strings.Split(md, "\n") {
		if strings.HasPrefix(line, header) {
			in = true
			continue
		}
		if !in {
			continue
		}
		if !strings.HasPrefix(line, "|") {
			break
		}
		if strings.HasPrefix(line, "| ---") {
			continue
		}
		cells := tableCells(line)
		if len(cells) < 2 {
			continue
		}
		for _, p := range splitPhrases(cells[0]) {
			p = strings.ToLower(strings.TrimSpace(p))
			if p == "" {
				continue
			}
			out = append(out, wordRule{Phrase: p, Say: cells[1]})
		}
	}
	return out
}

// parseTransitionTable reads the "Job | Words" rows into job to words.
func parseTransitionTable(md string) map[string][]string {
	out := map[string][]string{}
	in := false
	for _, line := range strings.Split(md, "\n") {
		if strings.HasPrefix(line, "| Job | Words |") {
			in = true
			continue
		}
		if !in {
			continue
		}
		if !strings.HasPrefix(line, "|") {
			break
		}
		if strings.HasPrefix(line, "| ---") {
			continue
		}
		cells := tableCells(line)
		if len(cells) < 2 {
			continue
		}
		var words []string
		for _, w := range strings.Split(cells[1], ",") {
			if w = strings.TrimSpace(w); w != "" {
				words = append(words, w)
			}
		}
		out[cells[0]] = words
	}
	return out
}

// tableCells splits a markdown table row into trimmed cells, removing bold
// markers and markdown escapes.
func tableCells(line string) []string {
	line = strings.TrimSpace(line)
	line = strings.TrimPrefix(line, "|")
	line = strings.TrimSuffix(line, "|")
	parts := strings.Split(line, "|")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		p = strings.ReplaceAll(p, "**", "")
		p = strings.ReplaceAll(p, `\_`, "_")
		out = append(out, p)
	}
	return out
}

// splitPhrases splits a "Do not say" cell that lists variants, such as
// "assist, assistance", into separate phrases. A cell with a placeholder, such
// as "for example, ______ etc.", stays whole.
func splitPhrases(cell string) []string {
	cell = strings.TrimSpace(cell)
	if strings.Contains(cell, "_") || !strings.Contains(cell, ",") {
		return []string{cell}
	}
	parts := strings.Split(cell, ",")
	for _, p := range parts {
		if len(strings.Fields(p)) > 2 {
			return []string{cell}
		}
	}
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		out = append(out, strings.TrimSpace(p))
	}
	return out
}

// compileWordMatchers builds one case-insensitive, word-bounded regex per
// matchable rule. A phrase that starts or ends with a non-word character, such
// as "/ (slash)", is skipped.
func compileWordMatchers(rules []wordRule) []wordMatcher {
	var out []wordMatcher
	for _, r := range rules {
		pat := wordBoundaryPattern(r.Phrase)
		if pat == "" {
			continue
		}
		re, err := regexp.Compile(pat)
		if err != nil {
			continue
		}
		out = append(out, wordMatcher{re: re, rule: r})
	}
	return out
}

// wordBoundaryPattern wraps a phrase in ASCII word boundaries, so "use" does
// not match "user" and "in order to" still matches after a comma.
func wordBoundaryPattern(p string) string {
	rs := []rune(p)
	if len(rs) == 0 || !isWordRune(rs[0]) || !isWordRune(rs[len(rs)-1]) {
		return ""
	}
	return `(?i)(^|[^A-Za-z0-9_])` + regexp.QuoteMeta(p) + `($|[^A-Za-z0-9_])`
}

func isWordRune(r rune) bool {
	return r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9'
}
