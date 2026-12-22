package humanize

import (
	"fmt"
	"net/url"
	"path"
	"regexp"
	"sort"
	"strings"
)

// Finding is one link problem the checker found. Line is 1-based.
type Finding struct {
	Line    int
	Message string
}

var (
	// inlineLink matches an inline markdown link or image and captures its
	// destination: [text](dest) or ![alt](dest), with an optional title.
	inlineLink = regexp.MustCompile(`!?\[[^\]\n]*\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)`)
	// refDef matches a reference link definition at the start of a line:
	// [id]: dest "optional title".
	refDef = regexp.MustCompile(`^[ \t]*\[[^\]\n]+\]:\s*<?(\S+?)>?(?:\s+.*)?$`)
	// codeSpan matches an inline code span, so a path written in code is not
	// scanned as a link.
	codeSpan = regexp.MustCompile("`[^`]*`")
	// fileExt matches a trailing file extension such as .md or .go.
	fileExt = regexp.MustCompile(`\.[A-Za-z0-9]{1,8}$`)
)

// Check scans markdown text for plain-language problems and returns them in
// line order. The checks are pattern checks only: they read the text, not git
// or the network, so they catch a wrong shape, not a dead page.
func Check(text string) []Finding {
	lines := strings.Split(text, "\n")
	fenced := fencedLines(lines)
	out := checkLinks(lines, fenced)
	out = append(out, checkProse(lines, fenced)...)
	sort.SliceStable(out, func(i, j int) bool { return out[i].Line < out[j].Line })
	return out
}

// fencedLines marks the lines inside a fenced code block, and the fence lines
// themselves, so no check reads code as prose.
func fencedLines(lines []string) []bool {
	fenced := make([]bool, len(lines))
	in := false
	for i, line := range lines {
		t := strings.TrimSpace(line)
		if strings.HasPrefix(t, "```") || strings.HasPrefix(t, "~~~") {
			in = !in
			fenced[i] = true
			continue
		}
		fenced[i] = in
	}
	return fenced
}

// checkLinks runs the link checks on every markdown link destination.
func checkLinks(lines []string, fenced []bool) []Finding {
	var out []Finding
	for i, line := range lines {
		if fenced[i] {
			continue
		}
		line = codeSpan.ReplaceAllString(line, "")
		var dests []string
		for _, m := range inlineLink.FindAllStringSubmatch(line, -1) {
			dests = append(dests, m[1])
		}
		if m := refDef.FindStringSubmatch(line); m != nil {
			dests = append(dests, m[1])
		}
		for _, d := range dests {
			if msg := linkProblem(d); msg != "" {
				out = append(out, Finding{Line: i + 1, Message: msg})
			}
		}
	}
	return out
}

// linkProblem returns a finding message for one link destination, or "".
// A valid link is a full URL with a host, an in-page #anchor, a mailto: or
// tel: link, or an /assets/ path. Any other destination is a local path.
func linkProblem(dest string) string {
	d := strings.TrimSpace(dest)
	if d == "" || strings.HasPrefix(d, "#") || strings.HasPrefix(d, "/assets/") {
		return ""
	}
	lower := strings.ToLower(d)
	if strings.HasPrefix(lower, "mailto:") || strings.HasPrefix(lower, "tel:") {
		return ""
	}
	if strings.HasPrefix(d, "//") {
		d = "https:" + d
	}
	u, err := url.Parse(d)
	if err != nil || u.Scheme == "" || u.Host == "" {
		return localPathMessage(d)
	}
	if strings.HasPrefix(u.Path, "/assets/") {
		return fmt.Sprintf("asset link has a host; use the path alone: %s", u.Path)
	}
	if strings.HasPrefix(u.Path, "/Users/") || strings.HasPrefix(u.Path, "/home/") || strings.HasPrefix(u.Path, "/private/") || strings.HasPrefix(u.Path, "/tmp/") {
		return localPathMessage(u.Path)
	}
	if isPorterHost(u) && fileExt.MatchString(path.Base(u.Path)) {
		return fmt.Sprintf("link points at a file on the Porter host %s; use a GitHub permalink for a repo file, or a code span for a file outside git", u.Host)
	}
	return ""
}

// localPathMessage names a link destination that is not a full URL or an
// /assets/ path and says what to write instead.
func localPathMessage(p string) string {
	base := path.Base(strings.ReplaceAll(p, "\\", "/"))
	if base == "" || base == "." || base == "/" {
		base = p
	}
	return fmt.Sprintf("link %s is not a full URL or an /assets/ path. The UI adds the server host. Use a full URL, a code span `%s`, or a GitHub permalink if the file is in a repo", p, base)
}

// isPorterHost reports whether a URL names the Porter server rather than a
// public site. The list covers the deployed host names and the local dev
// server; an unknown host is left alone.
func isPorterHost(u *url.URL) bool {
	h := strings.ToLower(u.Hostname())
	for _, known := range []string{"porter.href.cat", "porter.run", "porter.dev", "porter.local"} {
		if h == known || strings.HasSuffix(h, "."+known) {
			return true
		}
	}
	return h == "localhost" || h == "127.0.0.1"
}
