package tools

import (
	"context"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func runInDir(t *testing.T, d *Dispatcher, dir, name string, args []byte) string {
	t.Helper()
	stream, err := d.RunDir(context.Background(), name, args, dir)
	if err != nil {
		t.Fatalf("RunDir %s: %v", name, err)
	}
	b, err := io.ReadAll(stream)
	_ = stream.Close()
	if err != nil {
		t.Fatalf("ReadAll %s: %v", name, err)
	}
	return string(b)
}

// TestCheckPlainLanguageText verifies the tool checks text passed directly and
// prints line-numbered findings.
func TestCheckPlainLanguageText(t *testing.T) {
	d := NewDispatcher()
	res := runInDir(t, d, "", CheckPlainLanguageTool, []byte(`{"text":"[notes](/Users/me/notes.md)"}`))
	if !strings.Contains(res, "line 1:") || !strings.Contains(res, "not a full URL") {
		t.Errorf("text result = %q, want a line 1 finding", res)
	}
}

// TestCheckPlainLanguagePath verifies the tool reads a markdown file and
// reports a finding from the word table.
func TestCheckPlainLanguagePath(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "draft.md"), []byte("in order to finish\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	res := runInDir(t, NewDispatcher(), dir, CheckPlainLanguageTool, []byte(`{"path":"draft.md"}`))
	if !strings.Contains(res, `wordy phrase "in order to": say "to"`) {
		t.Errorf("path result = %q, want the word table finding", res)
	}
}

// TestCheckPlainLanguageCleanText verifies a clean text prints one line. The
// line asks the writer to read the draft against the rules.
func TestCheckPlainLanguageCleanText(t *testing.T) {
	res := runInDir(t, NewDispatcher(), "", CheckPlainLanguageTool, []byte(`{"text":"alpha beta."}`))
	if !strings.Contains(res, "no pattern problems found") || !strings.Contains(res, "reread the draft") {
		t.Errorf("clean result = %q, want a clean message about the pattern check and a reread", res)
	}
}

// TestCheckPlainLanguageNeedsOneInput verifies the tool rejects neither or
// both of path and text.
func TestCheckPlainLanguageNeedsOneInput(t *testing.T) {
	d := NewDispatcher()
	for _, args := range []string{`{}`, `{"path":"a.md","text":"hello"}`, `{"path":"   "}`} {
		if _, err := d.Run(context.Background(), CheckPlainLanguageTool, []byte(args)); err == nil {
			t.Errorf("RunDir args %s: want error", args)
		}
	}
}
