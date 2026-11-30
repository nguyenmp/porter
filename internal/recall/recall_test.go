package recall

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"

	"porter/internal/humanize"
	"porter/internal/llm"
	"porter/internal/spool"
)

// buildContent returns a deterministic byte payload: headBytes 'h', middle m
// 'm's, tailBytes 't's, plus the shell tool's trailing exit line. Useful for
// asserting exact head/tail/middle separation.
func buildContent(m int) string {
	return strings.Repeat("h", HeadBytes) + strings.Repeat("m", m) + strings.Repeat("t", TailBytes) + "\nexit code: 0\n"
}

func TestMetaTruncationBoundaries(t *testing.T) {
	// Small output: not truncated; shown == total.
	small := "hi"
	if m := Meta(small); m.Truncated || m.TotalBytes != 2 || m.ShownBytes != 2 {
		t.Errorf("Meta(small) = %+v, want not truncated, 2/2", m)
	}
	// Exactly the head+tail budget: still not truncated (the whole thing fits).
	exact := strings.Repeat("x", HeadBytes+TailBytes)
	if m := Meta(exact); m.Truncated || m.ShownBytes != HeadBytes+TailBytes {
		t.Errorf("Meta(exact budget) = %+v, want not truncated", m)
	}
	// One byte over: truncated, shown is exactly head+tail.
	over := strings.Repeat("x", HeadBytes+TailBytes+1)
	if m := Meta(over); !m.Truncated || m.ShownBytes != HeadBytes+TailBytes {
		t.Errorf("Meta(over) = %+v, want truncated with shown=head+tail", m)
	}
}

func TestTruncateFormat(t *testing.T) {
	content := buildContent(1000)
	meta := Meta(content)
	got := Truncate(content, "call_1", meta)

	// The header states sizes (comma-formatted), how to load more via
	// recall_tool_output, and the spool_output alternative for shell work.
	expectedHeader := fmt.Sprintf("[tool output: %s of %s bytes (head); last %s shown below.  To load more: recall_tool_output(call_id=\"call_1\", offset=%d, max_bytes=%d).  To save the full output to a file for shell instead: spool_output(call_id=\"call_1\").]",
		comma(HeadBytes), comma(len(content)), bytesLabel(TailBytes), HeadBytes, len(content)-HeadBytes)
	if !strings.Contains(got, expectedHeader) {
		t.Errorf("truncation header missing/wrong:\n%s", got)
	}
	// Head bytes present at the start of the body.
	if !strings.HasPrefix(got, "[tool output:") {
		t.Errorf("truncated output must start with the header")
	}
	// The middle is gone, replaced by an omitted marker.
	if strings.Contains(got, strings.Repeat("m", 1000)) {
		t.Errorf("truncated output must omit the middle bytes")
	}
	expectedOmitted := fmt.Sprintf("[... %s omitted ...]", bytesLabel(len(content)-HeadBytes-TailBytes))
	if !strings.Contains(got, expectedOmitted) {
		t.Errorf("truncated output missing omitted marker:\n%s", got)
	}
	// The tail (with the exit line) is preserved at the very end.
	if !strings.HasSuffix(got, content[len(content)-TailBytes:]) {
		t.Errorf("truncated output must end with the tail + exit line:\n%s", got)
	}
	// The head and a recall_tool_output at offset=head must line up exactly.
	head := content[:HeadBytes]
	if !strings.Contains(got, head) {
		t.Errorf("truncated output missing the head bytes")
	}
	// Idempotent: truncating an already-truncated form is a no-op.
	if again := Truncate(got, "call_1", meta); again != got {
		t.Errorf("Truncate is not idempotent")
	}
}

func TestTruncateFitsBudgetUnchanged(t *testing.T) {
	small := "hello\n"
	if got := Truncate(small, "call_1", Meta(small)); got != small {
		t.Errorf("Truncate on small output changed it: %q", got)
	}
}

func TestProjectModelView(t *testing.T) {
	full := buildContent(1000)
	big := llm.ToolResult("call_1", full)
	big.ToolOutput = Meta(full)

	small := llm.ToolResult("call_2", "tiny")
	small.ToolOutput = Meta("tiny")

	recallMsg := llm.ToolResult("call_3", "the window bytes should stay")
	recallMsg.ToolOutput = &llm.ToolOutputMeta{Recall: true, SourceCallID: "call_1", Offset: 1024, MaxBytes: 1000, TotalBytes: len(full), ShownBytes: 1000}

	noMeta := llm.ToolResult("call_4", buildContent(500))

	// The results answer these calls. The projection repairs a history that
	// leaves a call unanswered, so the calls have to be declared.
	assistant := llm.AssistantMessage("", "", []llm.ToolCall{
		{ID: "call_1", Type: "function", Function: llm.ToolFunction{Name: "shell", Arguments: "{}"}},
		{ID: "call_2", Type: "function", Function: llm.ToolFunction{Name: "shell", Arguments: "{}"}},
		{ID: "call_3", Type: "function", Function: llm.ToolFunction{Name: "shell", Arguments: "{}"}},
		{ID: "call_4", Type: "function", Function: llm.ToolFunction{Name: "shell", Arguments: "{}"}},
	})

	user := llm.UserMessage("hi")
	history := []llm.ChatMessage{user, assistant, big, small, recallMsg, noMeta}

	out := ProjectModelView(history)

	// Input is never mutated: history keeps the full output.
	if history[2].Content != full {
		t.Errorf("ProjectModelView mutated its input; history should hold the full output")
	}
	// The user's text goes out exactly as typed; the plain-language reminder
	// closes the view in a user message of its own.
	if out[0].Content != "hi" {
		t.Errorf("user message view = %q, want %q", out[0].Content, "hi")
	}
	if n := len(out); n != len(history)+1 {
		t.Fatalf("view has %d messages, want %d", n, len(history)+1)
	}
	if last := out[len(out)-1]; last.Role != "user" || last.Content != humanize.ReplyReminder {
		t.Errorf("view does not end on the reminder: role %q content %q", last.Role, last.Content)
	}
	// Big tool message truncated in the view.
	if !strings.HasPrefix(out[2].Content, "[tool output:") {
		t.Errorf("big tool message not truncated in the view: %.60s", out[2].Content)
	}
	// Small tool message unchanged.
	if out[3].Content != "tiny" {
		t.Errorf("small tool message changed: %q", out[3].Content)
	}
	// Recall message kept intact (the one exception to truncation).
	if out[4].Content != "the window bytes should stay" {
		t.Errorf("recall message truncated: %q", out[4].Content)
	}
	// A tool message without metadata is truncated too (uniform model view).
	if !strings.HasPrefix(out[5].Content, "[tool output:") {
		t.Errorf("meta-less big tool message not truncated: %.60s", out[5].Content)
	}
}

func TestServeWindow(t *testing.T) {
	full := buildContent(1000)
	history := []llm.ChatMessage{
		llm.UserMessage("hi"),
		llm.AssistantMessage("", "", []llm.ToolCall{{ID: "call_1", Type: "function", Function: llm.ToolFunction{Name: "shell", Arguments: "{}"}}}),
		llm.ToolResult("call_1", full),
	}

	// A window covering exactly the middle bytes.
	window, meta, err := ServeWindow(history, fmt.Sprintf(`{"call_id":"call_1","offset":%d,"max_bytes":1000}`, HeadBytes))
	if err != nil {
		t.Fatalf("ServeWindow: %v", err)
	}
	if meta.SourceCallID != "call_1" || meta.Offset != HeadBytes || meta.MaxBytes != 1000 || meta.TotalBytes != len(full) || meta.ShownBytes != 1000 {
		t.Errorf("meta = %+v", meta)
	}
	if !strings.Contains(window, strings.Repeat("m", 1000)) {
		t.Errorf("window missing the middle bytes")
	}
	if !strings.Contains(window, "[recall: recall_tool_output") {
		t.Errorf("window missing the recall header:\n%s", window)
	}
	// The window is the raw bytes; the head and this window line up exactly.
	if windowBytes := window[strings.Index(window, "\n")+1:]; windowBytes != full[HeadBytes:HeadBytes+1000] {
		t.Errorf("window bytes = %q..., want full[HeadBytes:HeadBytes+1000]", windowBytes[:20])
	}

	// Omitting max_bytes reads to the end of the output.
	toEnd, metaEnd, err := ServeWindow(history, fmt.Sprintf(`{"call_id":"call_1","offset":%d}`, HeadBytes))
	if err != nil {
		t.Fatalf("ServeWindow to-end: %v", err)
	}
	if metaEnd.MaxBytes != len(full)-HeadBytes {
		t.Errorf("to-end max_bytes = %d, want %d", metaEnd.MaxBytes, len(full)-HeadBytes)
	}
	if !strings.HasSuffix(toEnd, full[HeadBytes:]) {
		t.Errorf("to-end window must be the rest of the output")
	}

	// Unknown call_id is an error (the model may only read what it has seen).
	if _, _, err := ServeWindow(history, `{"call_id":"nope"}`); err == nil {
		t.Errorf("unknown call_id should error")
	}
	// Invalid arguments error.
	for _, args := range []string{`{"call_id":""}`, `{"call_id":"call_1","offset":-1}`, `{"call_id":"call_1","max_bytes":-1}`, `not json`} {
		if _, _, err := ServeWindow(history, args); err == nil {
			t.Errorf("args %q should error", args)
		}
	}
	// Offset beyond the end clamps to the end (an empty window), not an error.
	clamped, metaC, err := ServeWindow(history, `{"call_id":"call_1","offset":999999}`)
	if err != nil {
		t.Fatalf("ServeWindow clamp: %v", err)
	}
	if metaC.MaxBytes != 0 || metaC.Offset != len(full) {
		t.Errorf("clamped meta = %+v, want offset=total, max=0", metaC)
	}
	if !strings.HasSuffix(clamped, "(0 bytes) served to the model]\n") {
		t.Errorf("clamped window header = %q", clamped)
	}
}

func TestWindowTextAndPlaceholder(t *testing.T) {
	meta := &llm.ToolOutputMeta{Recall: true, SourceCallID: "call_1", Offset: 1024, MaxBytes: 1000, TotalBytes: 2549, ShownBytes: 1000}
	window := WindowText(meta, "MIDDLE")
	if !strings.HasPrefix(window, "[recall: recall_tool_output(call_id=\"call_1\", offset=1024, max_bytes=1000) -> bytes 1024-2024 of 2549 (1000 bytes) served to the model]\n") {
		t.Errorf("window text = %q", window)
	}
	if !strings.HasSuffix(window, "MIDDLE") {
		t.Errorf("window text must carry the window bytes")
	}
	placeholder := Placeholder(meta)
	if !strings.Contains(placeholder, "returned bytes 1024-2024 of 2549 (1000 bytes) to the model context") {
		t.Errorf("placeholder = %q", placeholder)
	}
	// The placeholder must NOT carry the window bytes (no duplication).
	if strings.Contains(placeholder, "MIDDLE") {
		t.Errorf("placeholder must not duplicate the window bytes")
	}
}

func TestDef(t *testing.T) {
	d := Def()
	if d.Function.Name != "recall_tool_output" {
		t.Errorf("Def name = %q", d.Function.Name)
	}
	params := d.Function.Parameters["properties"].(map[string]any)
	if _, ok := params["call_id"]; !ok {
		t.Errorf("Def missing call_id parameter")
	}
	if _, ok := params["offset"]; !ok {
		t.Errorf("Def missing offset parameter")
	}
	if _, ok := params["max_bytes"]; !ok {
		t.Errorf("Def missing max_bytes parameter")
	}
	required := d.Function.Parameters["required"].([]string)
	if len(required) != 1 || required[0] != "call_id" {
		t.Errorf("Def required = %v, want [call_id]", required)
	}
	// The schema must round-trip through JSON (the LLM sees it).
	if _, err := json.Marshal(d); err != nil {
		t.Errorf("Def does not marshal: %v", err)
	}
}

// TestTimingNote pins the exact bracketed wording the model view uses, so a
// format change is a deliberate, reviewed edit (the model may rely on it).
func TestTimingNote(t *testing.T) {
	at := time.Date(2025, 9, 4, 15, 42, 11, 0, time.UTC).UnixMilli()
	end := at + 8200 // 8.2s later (sub-10s keeps the one-decimal form)

	cases := []struct {
		name string
		msg  llm.ChatMessage
		want string
	}{
		{"user", func() llm.ChatMessage { m := llm.UserMessage("hi"); m.StartedAt = at; return m }(), "[sent 2025-09-04 15:42:11 UTC]"},
		{"user no clock", llm.UserMessage("hi"), ""},
		{"assistant reply", func() llm.ChatMessage {
			m := llm.AssistantMessage("hello", "", nil)
			m.StartedAt = at
			m.FinishedAt = end
			return m
		}(), "[replied 2025-09-04 15:42:19 UTC, took 8.2s]"},
		{"assistant tool-call frame (no prose)", func() llm.ChatMessage {
			m := llm.AssistantMessage("", "", []llm.ToolCall{{ID: "c1"}})
			m.StartedAt = at
			m.FinishedAt = end
			return m
		}(), ""},
		{"assistant started only", func() llm.ChatMessage { m := llm.AssistantMessage("hi", "", nil); m.StartedAt = at; return m }(), "[replied 2025-09-04 15:42:11 UTC]"},
		{"tool", func() llm.ChatMessage {
			m := llm.ToolResult("c", "out")
			m.StartedAt = at
			m.FinishedAt = end
			return m
		}(), "[ran 8.2s, finished 2025-09-04 15:42:19 UTC]"},
		{"tool finished inside one millisecond", func() llm.ChatMessage {
			m := llm.ToolResult("c", "out")
			m.StartedAt = at
			m.FinishedAt = at
			return m
		}(), "[ran 0.0s, finished 2025-09-04 15:42:11 UTC]"},
		{"tool cancelled", func() llm.ChatMessage {
			m := llm.ToolResult("c", "partial")
			m.StartedAt = at
			m.FinishedAt = end
			m.Cancelled = true
			return m
		}(), "[cancelled after 8.2s at 2025-09-04 15:42:19 UTC]"},
		{"tool no clock", llm.ToolResult("c", "out"), ""},
		{"system", func() llm.ChatMessage { m := llm.SystemMessage("notice"); m.StartedAt = at; return m }(), "[at 2025-09-04 15:42:11 UTC]"},
		{"system no clock", llm.SystemMessage("notice"), ""},
	}
	for _, c := range cases {
		if got := timingNote(c.msg); got != c.want {
			t.Errorf("%s: timingNote = %q, want %q", c.name, got, c.want)
		}
	}
}

// TestDurText covers the compact model-view duration forms.
func TestDurText(t *testing.T) {
	cases := []struct {
		ms   int64
		want string
	}{
		{0, "0.0s"},
		{1, "0.0s"},
		{800, "0.8s"},
		{2500, "2.5s"},
		{9500, "9.5s"},
		{12000, "12s"},
		{45000, "45s"},
		{192000, "3m 12s"},
		{180000, "3m"},
		{3900000, "1h 5m"},
		{7200000, "2h"},
	}
	for _, c := range cases {
		if got := durText(c.ms); got != c.want {
			t.Errorf("durText(%d) = %q, want %q", c.ms, got, c.want)
		}
	}
}

// TestProjectModelViewTiming verifies the projection annotates timed messages
// with the bracket header, leaves clock-less messages alone, never mutates its
// input, and puts the timing note in front of a truncation header when both
// apply.
func TestProjectModelViewTiming(t *testing.T) {
	at := time.Date(2025, 9, 4, 15, 42, 11, 0, time.UTC).UnixMilli()
	full := buildContent(1000)
	big := llm.ToolResult("call_big", full)
	big.StartedAt = at
	big.FinishedAt = at + 192000 // 3m 12s
	big.ToolOutput = Meta(full)

	user := llm.UserMessage("hi")
	user.StartedAt = at

	plain := llm.ToolResult("call_plain", "tiny") // no clocks

	// The two results answer these calls: the projection repairs a history that
	// leaves a call unanswered, so the calls have to be declared.
	assistant := llm.AssistantMessage("", "", []llm.ToolCall{
		{ID: "call_big", Type: "function", Function: llm.ToolFunction{Name: "shell", Arguments: "{}"}},
		{ID: "call_plain", Type: "function", Function: llm.ToolFunction{Name: "shell", Arguments: "{}"}},
	})

	history := []llm.ChatMessage{user, assistant, big, plain}
	out := ProjectModelView(history)

	// Input is never mutated (history still holds untimed, full content).
	if history[0].Content != "hi" || history[2].Content != full {
		t.Errorf("ProjectModelView mutated its input")
	}
	// A timed user message is annotated and keeps exactly the text the user
	// typed under the header; the reminder closes the view.
	if want := "[sent 2025-09-04 15:42:11 UTC]\nhi"; out[0].Content != want {
		t.Errorf("user view = %q, want %q", out[0].Content, want)
	}
	if last := out[len(out)-1]; last.Content != humanize.ReplyReminder {
		t.Errorf("view does not end on the reminder: %q", last.Content)
	}
	// A big timed tool result is truncated AND annotated, timing note first.
	if !strings.HasPrefix(out[2].Content, "[ran 3m 12s, finished 2025-09-04 15:45:23 UTC]\n[tool output:") {
		t.Errorf("big tool view = %.120s..., want timing note before truncation header", out[2].Content)
	}
	// A clock-less tool message is untouched (no fabricated note).
	if out[3].Content != "tiny" {
		t.Errorf("clock-less tool message changed: %q", out[3].Content)
	}
	// Re-projecting the OUTPUT would double-annotate, so the caller must always
	// project from stored history (which the agent does fresh each request).
	// Guard that the output of a single pass is deterministic.
	again := ProjectModelView(history)
	if again[0].Content != out[0].Content {
		t.Errorf("projection not deterministic across passes")
	}
}

// TestProjectModelViewReplyReminder verifies the projection closes the view with
// one user message carrying the plain-language reminder, and leaves the user's
// own messages exactly as typed. Placement is the point: a turn of forty tool
// calls separates the request from the reply, so a rule attached to the request
// was read once and then forgotten, while one at the end is the last thing the
// model reads before it writes. The reminder is model-view-only, like the
// timing note, so it never reaches the database or the UI.
func TestProjectModelViewReplyReminder(t *testing.T) {
	history := []llm.ChatMessage{
		llm.UserMessage("first"),
		llm.AssistantMessage("a reply", "", nil),
		llm.SystemMessage("exec notice"),
		llm.UserMessage("second"),
		// A tool result goes out as committed, but it still needs the call that
		// asked for it: the projection repairs a history that leaves a call
		// unanswered.
		llm.AssistantMessage("", "", []llm.ToolCall{
			{ID: "call_1", Type: "function", Function: llm.ToolFunction{Name: "shell", Arguments: "{}"}},
		}),
		llm.ToolResult("call_1", "tiny"),
	}
	out := ProjectModelView(history)

	// The reminder is the last message, alone in its own user turn.
	if n := len(out); n != len(history)+1 {
		t.Fatalf("view has %d messages, want %d", n, len(history)+1)
	}
	if last := out[len(out)-1]; last.Role != "user" || last.Content != humanize.ReplyReminder {
		t.Errorf("last message = (%q, %q), want a user message holding the reminder", last.Role, last.Content)
	}
	// Everything committed goes out as committed, the user's text included.
	for i, m := range history {
		if out[i].Role != m.Role || out[i].Content != m.Content {
			t.Errorf("out[%d] (role %s) changed: %q", i, out[i].Role, out[i].Content)
		}
	}
	// The input is never mutated: stored history stays exactly as typed.
	for _, m := range history {
		if strings.Contains(m.Content, humanize.ReplyReminder) {
			t.Errorf("stored history was mutated: role %s content %q", m.Role, m.Content)
		}
	}
	// A history that ends on the user's request gets the reminder after it, so
	// two user messages in a row go out. That shape is valid in the chat format,
	// and the reminder's opening clause keeps it from reading as a new request.
	short := ProjectModelView([]llm.ChatMessage{llm.UserMessage("just one")})
	if len(short) != 2 || short[0].Content != "just one" || short[1].Content != humanize.ReplyReminder {
		t.Errorf("single-request view = %v, want the request then the reminder", short)
	}
	// The guard keeps the projection idempotent: re-projecting a view does not
	// add a second reminder.
	again := ProjectModelView(out)
	if len(again) != len(out) {
		t.Errorf("re-projection added a message: %d -> %d", len(out), len(again))
	}
	if n := strings.Count(again[len(again)-1].Content, humanize.ReplyReminder); n != 1 {
		t.Errorf("reminder appears %d times in the view, want 1", n)
	}
}

// TestProjectModelViewSpoolHints verifies the spool_output nudge: a fully
// shown tool result at or above MinHintBytes gets the footer hint when the
// producing tool's output is data (shell), and not when the output is prose
// or already on disk (load_skill, the file tools), is a recall window, or is
// below the threshold. Truncated results carry the hint in their header
// instead and get no footer.
func TestProjectModelViewSpoolHints(t *testing.T) {
	data := strings.Repeat("x", 2000) // fully shown (under budget), >= 1KB
	dataCall := llm.ToolCall{ID: "call_data", Type: "function", Function: llm.ToolFunction{Name: "shell", Arguments: "{}"}}
	skillCall := llm.ToolCall{ID: "call_skill", Type: "function", Function: llm.ToolFunction{Name: "load_skill", Arguments: "{}"}}
	readCall := llm.ToolCall{ID: "call_read", Type: "function", Function: llm.ToolFunction{Name: "read_with_line_numbers", Arguments: "{}"}}
	smallCall := llm.ToolCall{ID: "call_small", Type: "function", Function: llm.ToolFunction{Name: "shell", Arguments: "{}"}}
	recallCall := llm.ToolCall{ID: "call_recall", Type: "function", Function: llm.ToolFunction{Name: "recall_tool_output", Arguments: "{}"}}
	truncatedCall := llm.ToolCall{ID: "call_trunc", Type: "function", Function: llm.ToolFunction{Name: "shell", Arguments: "{}"}}

	dataMsg := llm.ToolResult("call_data", data)
	dataMsg.ToolOutput = Meta(data)
	skillMsg := llm.ToolResult("call_skill", data)
	skillMsg.ToolOutput = Meta(data)
	readMsg := llm.ToolResult("call_read", data)
	readMsg.ToolOutput = Meta(data)
	smallMsg := llm.ToolResult("call_small", "tiny")
	smallMsg.ToolOutput = Meta("tiny")
	recallMsg := llm.ToolResult("call_recall", "window")
	recallMsg.ToolOutput = &llm.ToolOutputMeta{Recall: true, SourceCallID: "call_data", Offset: 0, MaxBytes: 6, TotalBytes: len(data), ShownBytes: 6}
	truncated := buildContent(1000) // over budget -> truncated
	truncatedMsg := llm.ToolResult("call_trunc", truncated)
	truncatedMsg.ToolOutput = Meta(truncated)

	history := []llm.ChatMessage{
		llm.AssistantMessage("", "", []llm.ToolCall{dataCall, skillCall, readCall, smallCall, recallCall, truncatedCall}),
		dataMsg, skillMsg, readMsg, smallMsg, recallMsg, truncatedMsg,
	}
	out := ProjectModelView(history)

	// shell output >= 1KB: nudge appended after the full content.
	if !strings.HasSuffix(out[1].Content, spool.FooterHint("call_data")) {
		t.Errorf("shell output >= 1KB missing spool hint:\n%.200s", out[1].Content)
	}
	// load_skill and read_with_line_numbers outputs: no hint (prose / on disk).
	if out[2].Content != data {
		t.Errorf("load_skill output got a spool hint: %.120s", out[2].Content)
	}
	if out[3].Content != data {
		t.Errorf("read_with_line_numbers output got a spool hint: %.120s", out[3].Content)
	}
	// Under 1KB: no hint.
	if out[4].Content != "tiny" {
		t.Errorf("small output changed: %q", out[4].Content)
	}
	// A recall window is never nudged.
	if out[5].Content != "window" {
		t.Errorf("recall window changed: %q", out[5].Content)
	}
	// A truncated result gets the header hint, not the footer.
	if strings.HasSuffix(out[6].Content, spool.FooterHint("call_trunc")) {
		t.Errorf("truncated output got the footer hint as well as the header")
	}
	if !strings.Contains(out[6].Content, "spool_output(call_id=\"call_trunc\")") {
		t.Errorf("truncated header missing the spool_output clause:\n%.200s", out[6].Content)
	}
}

// TestProjectModelViewAttachesToolImages checks that a picture a tool result
// carries (read_image) is attached to a user message that follows the turn's
// tool results, because a role-"tool" message holds text only. The committed
// history is left alone, and a second pass adds no duplicate.
func TestProjectModelViewAttachesToolImages(t *testing.T) {
	call := llm.ToolCall{ID: "call_1", Type: "function", Function: llm.ToolFunction{Name: "read_image", Arguments: "{}"}}
	toolMsg := llm.ToolResult("call_1", "read_image: shot.png saved as /assets/sessions/s/abc/shot.png (12 bytes).")
	toolMsg.ToolOutput = &llm.ToolOutputMeta{Images: []llm.ImagePart{{Name: "shot.png", URL: "/assets/sessions/s/abc/shot.png"}}}
	history := []llm.ChatMessage{
		llm.UserMessage("look"),
		llm.AssistantMessage("", "", []llm.ToolCall{call}),
		toolMsg,
		llm.AssistantMessage("the picture shows a cat", "", nil),
	}

	out := ProjectModelView(history)
	// One message for the image note, one for the closing reminder.
	if len(out) != len(history)+2 {
		t.Fatalf("projected %d messages, want %d", len(out), len(history)+2)
	}
	note := out[3]
	if !isAttachedImagesNote(note) {
		t.Fatalf("message 3 = %+v, want the attached-images note", note)
	}
	if len(note.Images) != 1 || note.Images[0].URL != "/assets/sessions/s/abc/shot.png" {
		t.Errorf("note images = %+v, want the asset the tool result named", note.Images)
	}
	if !strings.Contains(note.Content, "shot.png") {
		t.Errorf("note does not name the picture: %q", note.Content)
	}
	if !strings.HasPrefix(out[4].Content, "the picture shows a cat") {
		t.Errorf("message 4 = %q, want the assistant reply", out[4].Content)
	}
	// The stored history must never gain the note: it lives only in the model
	// view.
	if len(history) != 4 {
		t.Errorf("projection mutated its input; history has %d messages", len(history))
	}
	// A second pass reuses the note rather than attaching a duplicate.
	again := ProjectModelView(out)
	if len(again) != len(out) {
		t.Fatalf("re-projection produced %d messages, want %d", len(again), len(out))
	}
	for _, m := range again {
		if isAttachedImagesNote(m) && m.Role == "user" && strings.Contains(m.Content, "shot.png") && len(m.Images) == 0 {
			t.Errorf("re-projection dropped the note's images: %+v", m)
		}
	}
}

// TestProjectModelViewGroupsParallelToolImages checks that pictures from several
// tool results in one turn land in a single note after the whole run, never
// between a tool call and its results.
func TestProjectModelViewGroupsParallelToolImages(t *testing.T) {
	callA := llm.ToolCall{ID: "call_a", Type: "function", Function: llm.ToolFunction{Name: "read_image", Arguments: "{}"}}
	callB := llm.ToolCall{ID: "call_b", Type: "function", Function: llm.ToolFunction{Name: "read_image", Arguments: "{}"}}
	msgA := llm.ToolResult("call_a", "read_image: a.png saved as /assets/sessions/s/1/a.png")
	msgA.ToolOutput = &llm.ToolOutputMeta{Images: []llm.ImagePart{{Name: "a.png", URL: "/assets/sessions/s/1/a.png"}}}
	msgB := llm.ToolResult("call_b", "read_image: b.png saved as /assets/sessions/s/1/b.png")
	msgB.ToolOutput = &llm.ToolOutputMeta{Images: []llm.ImagePart{{Name: "b.png", URL: "/assets/sessions/s/1/b.png"}}}

	history := []llm.ChatMessage{
		llm.UserMessage("look at both"),
		llm.AssistantMessage("", "", []llm.ToolCall{callA, callB}),
		msgA,
		msgB,
	}
	out := ProjectModelView(history)
	// Both results, then one note, then the closing reminder.
	if len(out) != 6 {
		t.Fatalf("projected %d messages, want 6 (both results, then one note, then the reminder)", len(out))
	}
	if last := out[len(out)-1]; last.Content != humanize.ReplyReminder {
		t.Errorf("view does not end on the reminder: %q", last.Content)
	}
	if out[2].Role != "tool" || out[3].Role != "tool" {
		t.Fatalf("tool results are not adjacent: %q, %q", out[2].Role, out[3].Role)
	}
	note := out[4]
	if !isAttachedImagesNote(note) || len(note.Images) != 2 {
		t.Fatalf("note = %+v, want both pictures on one message", note)
	}
	if note.Images[0].Name != "a.png" || note.Images[1].Name != "b.png" {
		t.Errorf("note images = %+v, want a.png then b.png", note.Images)
	}
}

// TestProjectModelViewKeepsWhole checks a built-in skill body reaches the model
// in full. A rule set cut to a head and tail is half a rule set, which is what
// the plain-language load was before Whole existed.
func TestProjectModelViewKeepsWhole(t *testing.T) {
	full := buildContent(40000)
	skill := llm.ToolResult("call_1", full)
	skill.ToolOutput = &llm.ToolOutputMeta{Whole: true, TotalBytes: len(full), ShownBytes: len(full)}
	assistant := llm.AssistantMessage("", "", []llm.ToolCall{
		{ID: "call_1", Type: "function", Function: llm.ToolFunction{Name: "load_skill", Arguments: `{"name":"plain-language"}`}},
	})

	out := ProjectModelView([]llm.ChatMessage{llm.UserMessage("hi"), assistant, skill})
	if out[2].Content != full {
		t.Fatalf("whole skill body was cut to %d of %d bytes", len(out[2].Content), len(full))
	}
}
