package tools

import (
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"porter/internal/humanize"
	"porter/internal/llm"
)

// CheckPlainLanguageTool is the model-facing name of the plain-language
// checker. It scans a draft for link problems, counts, and wordy phrases by
// pattern.
const CheckPlainLanguageTool = "check_plain_language"

// checkPlainLanguageDef is the model-facing definition of check_plain_language.
// The tool takes a file path or text, so the model can check a file it
// drafted or a reply that only exists in its message.
func checkPlainLanguageDef() llm.Tool {
	return llm.Tool{
		Type: "function",
		Function: llm.Function{
			Name: CheckPlainLanguageTool,
			Description: "Check a draft for plain-language problems by pattern: bad links, over-long sentences and paragraphs, " +
				"em dashes, wordy phrases, AI-speak words, and places to reread (bare-label colons, negation words, dates, repeated openings, watch words). " +
				"Pass a file path or text, not both. Each finding gives the line number and a fix. " +
				"It reads no git history and makes no network calls.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"path": map[string]any{
						"type":        "string",
						"description": "File to read and check, relative to the working directory.",
					},
					"text": map[string]any{
						"type":        "string",
						"description": "Text to check instead of a file, such as a chat draft.",
					},
				},
			},
		},
	}
}

// runCheckPlainLanguageDir serves a check_plain_language call. Exactly one of
// path and text is required. Each finding prints as "line N: message". A clean
// text prints one line. The line says the pattern check passed and asks the
// writer to read the draft against the rules.
func runCheckPlainLanguageDir(args []byte, dir string) (io.ReadCloser, error) {
	var in struct {
		Path string `json:"path"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(args, &in); err != nil {
		return nil, fmt.Errorf("parse %s arguments: %w", CheckPlainLanguageTool, err)
	}
	hasPath := strings.TrimSpace(in.Path) != ""
	hasText := in.Text != ""
	if hasPath == hasText {
		return nil, fmt.Errorf("%s: pass exactly one of path or text", CheckPlainLanguageTool)
	}
	var text string
	if hasPath {
		path, err := resolveEditPath(dir, in.Path)
		if err != nil {
			return nil, err
		}
		text, err = readEditFile(path)
		if err != nil {
			return nil, err
		}
	} else {
		text = in.Text
	}
	var b strings.Builder
	findings := humanize.Check(text)
	if len(findings) == 0 {
		b.WriteString("no pattern problems found. This check reads patterns only, so reread the draft against the rules before you send it.\n")
	}
	for _, f := range findings {
		fmt.Fprintf(&b, "line %d: %s\n", f.Line, f.Message)
	}
	return &stringStream{strings.NewReader(b.String())}, nil
}
