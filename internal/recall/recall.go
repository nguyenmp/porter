// Package recall owns the model-view projection that trims oversized tool
// results and the recall_tool_output tool that loads the trimmed bytes back.
//
// A tool result is stored in the database and broadcast to the UI in full;
// only the model's view — the history sent on each LLM request — is truncated
// to a head + tail slice, with a recall_tool_output tool the model can call to read
// any byte window of the original output. recall_tool_output results are the one
// exception to truncation: the window bytes are served to the model's context
// in full (for the current turn only), while the persisted/broadcast copy is a
// short placeholder, so the window is never duplicated in the database. A
// built-in skill body is the other exception (ToolOutputMeta.Whole): it is a
// rule set the model has to apply whole, so the projection never cuts it.
//
// Truncation is byte-exact: the head is [0, HeadBytes), the tail is the last
// TailBytes, and recall_tool_output offsets address the raw output bytes, so the head
// and a recall_tool_output(offset=HeadBytes) continue with no gap. A UTF-8 rune split
// at a seam is tolerated (tokenizers are byte-tolerant); line-based reads are a
// future option. HeadBytes/TailBytes are hard-coded here — deliberately not
// configurable — and tuned with code edits when needed.
package recall

import (
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"

	"porter/internal/humanize"
	"porter/internal/llm"
	"porter/internal/spool"
)

// ReadOutputTool is the model-facing name of the recall tool.
const ReadOutputTool = "recall_tool_output"

// HeadBytes and TailBytes are the hard-coded head and tail slice sizes of the
// model-view truncation. They are not configurable; tune them here if the
// budget needs to change.
const (
	HeadBytes = 8192
	TailBytes = 8192
)

// truncationHeaderPrefix marks a message already in truncated model-view form,
// so the projection stays idempotent even if it ever runs over an
// already-truncated message.
const truncationHeaderPrefix = "[tool output:"

// Meta describes how a tool result's full content is presented to the model.
// It returns non-nil for every tool result (small ones included) so the UI
// badge and the model-view projection have a uniform record.
func Meta(content string) *llm.ToolOutputMeta {
	total := len(content)
	m := &llm.ToolOutputMeta{TotalBytes: total}
	if total > HeadBytes+TailBytes {
		m.Truncated = true
		m.ShownBytes = HeadBytes + TailBytes
	} else {
		m.ShownBytes = total
	}
	return m
}

// ProjectModelView returns the model's view of committed history: every
// role-"tool" message whose content is larger than the head+tail budget is
// replaced with its truncated form, unless it is a Recall message (a recall_tool_output
// window, which is already the bytes the model asked for). The returned slice
// is a fresh copy and the input is never mutated, because History always holds
// the full output — the projection is applied fresh on each request, so it can
// never compound.
//
// The projection also annotates each message with a compact timing header
// (e.g. "[sent 2025-09-04 15:42:11 UTC]" on a user message, "[ran 3m 12s,
// finished ...]" on a tool result) so the model can see when things happened
// and how long its tools ran. And it closes the view with one user message
// carrying the plain-language reminder (humanize.ReplyReminder), so the writing
// style is the last thing the model reads before it writes a reply, not a copy
// buried in the first user message of the turn. A turn of forty tool calls puts
// the request far from the reply, and a rule that sat next to the request was
// read once and then forgotten. The clocks are json:"-" on ChatMessage — they
// never serialize as fields — so this bracketed text (in the content, the same
// way truncation and recall hints are presented) is the only route by which
// timing reaches the model, and it exists solely on this outgoing copy:
// history, the database, and the UI are never annotated. Timestamps and the
// reminder are deterministic (derived from committed clocks and a constant), so
// they never bust the provider's prefix cache.
func ProjectModelView(msgs []llm.ChatMessage) []llm.ChatMessage {
	// Every request must answer every tool call it carries: a provider rejects
	// history where a call has no result, which is what a stop or a restart
	// mid-run leaves behind. Repair here as well as on load, so the request the
	// provider sees is well formed whatever produced the history.
	msgs = llm.RepairToolCalls(msgs)
	// producerByCall maps each tool_call id to the tool that produced it
	// (found on the assistant message that advertised the call), so the
	// projection can keep spool_output hints off tools whose output is prose
	// or already lives on disk (see spool.ShouldHint).
	producers := make(map[string]string, len(msgs))
	for i := range msgs {
		for _, tc := range msgs[i].ToolCalls {
			if _, ok := producers[tc.ID]; !ok {
				producers[tc.ID] = tc.Function.Name
			}
		}
	}
	out := make([]llm.ChatMessage, 0, len(msgs))
	// pending holds the pictures a run of tool messages has produced but not
	// yet attached. They are attached once, on a user message after the whole
	// run: a provider rejects a message that breaks up a tool call and its
	// results.
	var pending []llm.ImagePart
	var pendingNames []string
	flushImages := func() {
		if len(pending) == 0 {
			return
		}
		out = append(out, llm.ChatMessage{
			Role:    "user",
			Content: attachedImagesNote(pendingNames),
			Images:  pending,
		})
		pending = nil
		pendingNames = nil
	}
	for i, m := range msgs {
		if m.Role != "tool" {
			flushImages()
		}
		if m.Role == "tool" {
			if meta := m.ToolOutput; meta != nil && (meta.Recall || meta.Whole) {
				// recall_tool_output window, or a built-in skill body: keep the
				// full bytes in the model view whatever the size.
			} else if !strings.HasPrefix(m.Content, truncationHeaderPrefix) {
				if m.ToolOutput == nil {
					// A tool message without metadata (e.g. committed before
					// this feature, or a bare role-"tool" message): derive the
					// presentation from the content so the model view is
					// uniformly truncated.
					m.ToolOutput = Meta(m.Content)
				}
				m.Content = Truncate(m.Content, m.ToolCallID, m.ToolOutput)
				// A fully-shown output big enough to be data earns a one-line
				// spool_output nudge (a truncated output already carries it in
				// the header, above the head/tail). The hint only fires for
				// tools whose output is not prose or an existing file.
				if !m.ToolOutput.Truncated && m.ToolOutput.TotalBytes >= spool.MinHintBytes &&
					spool.ShouldHint(producers[m.ToolCallID]) {
					m.Content += spool.FooterHint(m.ToolCallID)
				}
			}
			// Pictures this result carries (read_image) ride along to the user
			// message after the run. A second pass over an already-projected
			// view already has that note, so the projection reuses it instead
			// of attaching a duplicate.
			if m.ToolOutput != nil && len(m.ToolOutput.Images) > 0 && !imagesAlreadyAttached(msgs, i) {
				pending = append(pending, m.ToolOutput.Images...)
				for _, img := range m.ToolOutput.Images {
					pendingNames = append(pendingNames, imageLabel(img))
				}
			}
		}
		// Timing annotation comes last so it always sits in front of any
		// truncation/recall header, and the stored content is never touched.
		if m.Content != "" {
			if note := timingNote(m); note != "" {
				m.Content = note + "\n" + m.Content
			}
		}
		out = append(out, m)
	}
	flushImages()
	// The plain-language reminder closes the view, so the model reads it last,
	// right before it writes. It rides in its own user message rather than in
	// the user's text: the stored message, the database, and the UI keep exactly
	// what the user typed. Two user messages in a row are valid in the chat
	// format, and the reminder is worded as a condition on how the turn ends
	// ("when your turn ends") so the model does not read it as a fresh request
	// and stop working. The equality guard keeps the projection idempotent: a
	// second projection over an already-projected view ends on the reminder and
	// adds nothing.
	if n := len(out); n > 0 && out[n-1].Content != humanize.ReplyReminder {
		out = append(out, llm.UserMessage(humanize.ReplyReminder))
	}
	return out
}

// attachedImagesPrefix marks the user message the projection adds to carry the
// pictures a tool result produced (read_image). The note is never stored in
// history and never shown to the user: it exists only on the outgoing copy, so
// the model can see the picture a tool handed it.
const attachedImagesPrefix = "[read_image:"

// isAttachedImagesNote reports whether a message is the projection's attached
// images note.
func isAttachedImagesNote(m llm.ChatMessage) bool {
	return m.Role == "user" && strings.HasPrefix(m.Content, attachedImagesPrefix)
}

// attachedImagesNote is the text of the note, naming the pictures so the model
// can tie each one to the tool result that produced it.
func attachedImagesNote(names []string) string {
	return attachedImagesPrefix + " the pictures a tool read are attached here: " + strings.Join(names, ", ") + "]"
}

// imageLabel names one attached image for the note: its file name, or its
// location when it has none.
func imageLabel(img llm.ImagePart) string {
	if img.Name != "" {
		return img.Name
	}
	return img.URL
}

// imagesAlreadyAttached reports whether the images note for the run of tool
// messages containing msgs[i] is already present in the input. That is true on
// a second pass over an already-projected view, where the note the first pass
// added is still there; the projection then reuses it rather than attaching a
// duplicate.
func imagesAlreadyAttached(msgs []llm.ChatMessage, i int) bool {
	j := i
	for j+1 < len(msgs) && msgs[j+1].Role == "tool" {
		j++
	}
	return j+1 < len(msgs) && isAttachedImagesNote(msgs[j+1])
}

// timingNote returns the bracketed timing annotation for a committed message,
// or "" when it has no timing worth showing. UTC everywhere (the model must not
// guess a timezone), seconds-precise, and deliberately terse to keep the token
// cost down. Assistant messages that only carry tool calls (no prose) get no
// note — there is no text to hang it on, and the tool result that follows
// carries its own duration.
func timingNote(m llm.ChatMessage) string {
	switch m.Role {
	case "user":
		if m.StartedAt > 0 {
			return fmt.Sprintf("[sent %s]", utcStamp(m.StartedAt))
		}
	case "assistant":
		// The note places the reply on the timeline by when it completed; the
		// span is the request's generation time (thinking + writing).
		if m.Content == "" {
			return ""
		}
		if m.StartedAt > 0 && m.FinishedAt >= m.StartedAt {
			return fmt.Sprintf("[replied %s, took %s]", utcStamp(m.FinishedAt), durText(m.FinishedAt-m.StartedAt))
		}
		if m.StartedAt > 0 {
			return fmt.Sprintf("[replied %s]", utcStamp(m.StartedAt))
		}
	case "tool":
		if m.StartedAt > 0 && m.FinishedAt >= m.StartedAt {
			if m.Cancelled {
				return fmt.Sprintf("[cancelled after %s at %s]", durText(m.FinishedAt-m.StartedAt), utcStamp(m.FinishedAt))
			}
			if m.TimedOut {
				return fmt.Sprintf("[timed out after %s at %s]", durText(m.FinishedAt-m.StartedAt), utcStamp(m.FinishedAt))
			}
			return fmt.Sprintf("[ran %s, finished %s]", durText(m.FinishedAt-m.StartedAt), utcStamp(m.FinishedAt))
		}
	case "system":
		if m.StartedAt > 0 {
			return fmt.Sprintf("[at %s]", utcStamp(m.StartedAt))
		}
	}
	return ""
}

// utcStamp renders an epoch-ms clock as the UTC wall-clock time the model view
// uses ("2025-09-04 15:42:11 UTC").
func utcStamp(ms int64) string {
	if ms <= 0 {
		return ""
	}
	return time.UnixMilli(ms).UTC().Format("2006-01-02 15:04:05 UTC")
}

// durText renders a duration for the model view in compact prose: one decimal
// under 10s, whole seconds up to a minute, then "Nm Ns" up to an hour, then
// "Nh Nm". Terse to minimize tokens. A span that rounds to zero (a call that
// finished inside one millisecond) still renders, so a timing header never
// shows a blank duration.
func durText(ms int64) string {
	if ms <= 0 {
		return "0.0s"
	}
	if ms < 10000 {
		return fmt.Sprintf("%.1fs", float64(ms)/1000)
	}
	total := (ms + 500) / 1000 // rounded whole seconds
	if total < 60 {
		return fmt.Sprintf("%ds", total)
	}
	m := total / 60
	if m < 60 {
		if s := total % 60; s > 0 {
			return fmt.Sprintf("%dm %ds", m, s)
		}
		return fmt.Sprintf("%dm", m)
	}
	h := m / 60
	m %= 60
	if m > 0 {
		return fmt.Sprintf("%dh %dm", h, m)
	}
	return fmt.Sprintf("%dh", h)
}

// Truncate renders content in the model view's truncated form: a header that
// states the sizes and how to load the rest, the first HeadBytes bytes, an
// omitted marker, and the last TailBytes bytes. It returns content unchanged
// when it fits within the head+tail budget. callID is the tool_call_id the
// recall_tool_output hint addresses (the message's ToolCallID).
func Truncate(content, callID string, meta *llm.ToolOutputMeta) string {
	if meta.TotalBytes <= HeadBytes+TailBytes {
		return content
	}
	if strings.HasPrefix(content, truncationHeaderPrefix) {
		return content
	}
	head := content[:HeadBytes]
	tail := content[meta.TotalBytes-TailBytes:]
	omitted := meta.TotalBytes - HeadBytes - TailBytes
	var b strings.Builder
	fmt.Fprintf(&b, "[tool output: %s of %s bytes (head); last %s shown below.  To load more: "+ReadOutputTool+"(call_id=%q, offset=%d, max_bytes=%d).  To save the full output to a file for shell instead: "+spool.OutputTool+"(call_id=%q).]\n",
		comma(HeadBytes), comma(meta.TotalBytes), bytesLabel(TailBytes), callID, HeadBytes, meta.TotalBytes-HeadBytes, callID)
	b.WriteString(head)
	fmt.Fprintf(&b, "\n[... %s omitted ...]\n", bytesLabel(omitted))
	b.WriteString(tail)
	return b.String()
}

// bytesLabel renders a byte count in prose: "1 byte" or "1,024 bytes".
func bytesLabel(n int) string {
	if n == 1 {
		return "1 byte"
	}
	return comma(n) + " bytes"
}

// comma formats n with thousands separators ("1048576" -> "1,048,576").
func comma(n int) string {
	s := strconv.Itoa(n)
	var b strings.Builder
	for i, c := range s {
		if i > 0 && (len(s)-i)%3 == 0 {
			b.WriteByte(',')
		}
		b.WriteRune(c)
	}
	return b.String()
}

// readOutputArgs is the parsed recall_tool_output tool call.
type readOutputArgs struct {
	CallID   string `json:"call_id"`
	Offset   int    `json:"offset"`
	MaxBytes int    `json:"max_bytes"`
}

// ServeWindow handles a recall_tool_output call against the turn's committed history.
// It returns the window text served to the model (a short header plus the
// window bytes), the metadata describing the recall, or an error when the
// arguments are invalid or the call_id is unknown. The agent serves it from
// in-memory history so it works for any execution provider and never crosses
// the exec channel. Omitting max_bytes reads to the end of the output, so
// loading a large result takes a single call rather than a loop.
func ServeWindow(history []llm.ChatMessage, args string) (string, *llm.ToolOutputMeta, error) {
	var in readOutputArgs
	if err := json.Unmarshal([]byte(args), &in); err != nil {
		return "", nil, fmt.Errorf("parse recall_tool_output arguments: %w", err)
	}
	if in.CallID == "" {
		return "", nil, errors.New("recall_tool_output: call_id is required")
	}
	if in.Offset < 0 {
		return "", nil, errors.New("recall_tool_output: offset must be >= 0")
	}
	if in.MaxBytes < 0 {
		return "", nil, errors.New("recall_tool_output: max_bytes must be >= 0")
	}
	var data []byte
	var total int
	for _, m := range history {
		if m.Role == "tool" && m.ToolCallID == in.CallID {
			data = []byte(m.Content)
			total = len(m.Content)
			break
		}
	}
	if data == nil {
		return "", nil, fmt.Errorf("recall_tool_output: unknown call_id %q (it must be a tool result in this conversation's history)", in.CallID)
	}
	offset := in.Offset
	if offset > total {
		offset = total
	}
	max := total - offset
	if in.MaxBytes > 0 && in.MaxBytes < max {
		max = in.MaxBytes
	}
	meta := &llm.ToolOutputMeta{
		Recall:       true,
		SourceCallID: in.CallID,
		Offset:       offset,
		MaxBytes:     max,
		TotalBytes:   total,
		ShownBytes:   max,
	}
	window := string(data[offset : offset+max])
	return WindowText(meta, window), meta, nil
}

// WindowText renders the text served to the model for a recall_tool_output window: a
// header identifying the window, then the window bytes.
func WindowText(meta *llm.ToolOutputMeta, window string) string {
	return fmt.Sprintf("[recall: "+ReadOutputTool+"(call_id=%q, offset=%d, max_bytes=%d) -> bytes %d-%d of %d (%d bytes) served to the model]\n%s",
		meta.SourceCallID, meta.Offset, meta.MaxBytes, meta.Offset, meta.Offset+meta.MaxBytes, meta.TotalBytes, meta.MaxBytes, window)
}

// Placeholder renders the persisted/broadcast copy of a recall_tool_output result: a
// short notice instead of the window bytes, so the window is never duplicated
// in the database (the full output lives once, under the source tool result).
// The placeholder still keys the tool message to its call, so the assistant's
// tool_call keeps a role-"tool" sibling (providers reject a call with no
// result), and it records what was served so the UI — and the model on the
// next turn — can see the recall happened.
func Placeholder(meta *llm.ToolOutputMeta) string {
	return fmt.Sprintf("[recall: "+ReadOutputTool+"(call_id=%q, offset=%d, max_bytes=%d) returned bytes %d-%d of %d (%d bytes) to the model context; call "+ReadOutputTool+" to load a different window]",
		meta.SourceCallID, meta.Offset, meta.MaxBytes, meta.Offset, meta.Offset+meta.MaxBytes, meta.TotalBytes, meta.MaxBytes)
}

// Def is the model-facing definition of the recall_tool_output tool. The agent
// declares it on every request so a model that receives a truncated tool result
// can load more. Omitted max_bytes reads to the end of the output, so loading a
// large result takes a single call.
func Def() llm.Tool {
	return llm.Tool{
		Type: "function",
		Function: llm.Function{
			Name: ReadOutputTool,
			Description: "Load more of a tool result that was truncated in your context. Tool results larger than " +
				strconv.Itoa(HeadBytes+TailBytes) + " bytes are shown as a head and tail with a recall_tool_output hint. " +
				"call_id is the id of the original tool call (shown in the truncation header), offset is the byte offset " +
				"to start at (default 0), and max_bytes limits the returned window — omit it to read the rest of the " +
				"output in one call. Offsets address the raw output bytes.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"call_id": map[string]any{
						"type":        "string",
						"description": "The tool_call_id of the original tool result to read (shown in its truncation header).",
					},
					"offset": map[string]any{
						"type":        "integer",
						"description": "Byte offset into the output to start at (default 0).",
					},
					"max_bytes": map[string]any{
						"type":        "integer",
						"description": "Maximum bytes to return (default: the rest of the output, to the end).",
					},
				},
				"required": []string{"call_id"},
			},
		},
	}
}
