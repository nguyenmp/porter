package agent

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	gifenc "image/gif"
	"image/png"
	"io"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"porter/internal/api"
	"porter/internal/asset"
	"porter/internal/codec"
	"porter/internal/config"
	"porter/internal/humanize"
	"porter/internal/llm"
	"porter/internal/recall"
	"porter/internal/tools"
)

// toolServer serves one tool-calling turn then a plain-text reply, capturing
// each request's messages and whether tools were declared.
func toolServer(t *testing.T) (*httptest.Server, func() ([][]json.RawMessage, []bool)) {
	t.Helper()
	var mu sync.Mutex
	var captured [][]json.RawMessage
	var hadTools []bool

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []json.RawMessage `json:"messages"`
			Tools    []json.RawMessage `json:"tools"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode request: %v", err)
		}
		mu.Lock()
		captured = append(captured, req.Messages)
		hadTools = append(hadTools, len(req.Tools) > 0)
		mu.Unlock()

		w.Header().Set("Content-Type", "text/event-stream")
		n := len(hadTools)
		if n == 1 {
			// First turn: ask for a tool call (arguments stream in pieces), with reasoning.
			fmt.Fprintf(w,
				`data: {"choices":[{"delta":{"reasoning_content":"deciding to call the shell"},"finish_reason":null}]}`+"\n\n"+
					`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"shell","arguments":"{\"command\":\"echo hi\",\"porter_action_desc"}}]},"finish_reason":null}]}`+"\n\n"+
					`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ription\":\"say hi for the test\",\"porter_timeout_seconds\":30}"}}]},"finish_reason":"tool_calls"}]}`+"\n\n"+
					`data: [DONE]`+"\n")
		} else {
			// Second turn: reply plainly (with reasoning), with usage.
			fmt.Fprintf(w,
				`data: {"choices":[{"delta":{"reasoning_content":"wrapping up"},"finish_reason":null}]}`+"\n\n"+
					`data: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":3}}`+"\n\n"+
					`data: [DONE]`+"\n")
		}
	}))
	return srv, func() ([][]json.RawMessage, []bool) {
		mu.Lock()
		defer mu.Unlock()
		return captured, hadTools
	}
}

func TestRunTurnExecutesToolAndLoops(t *testing.T) {
	srv, snapshot := toolServer(t)
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)
	var text, jsonl bytes.Buffer

	emit := func(env api.Envelope) {
		switch env.Kind {
		case api.KindLLM:
			if env.Event == nil {
				return
			}
			ev := *env.Event
			EncodeJSON(&jsonl)(ev)
			Render(&text, false)(ev)
		case api.KindToolResult:
			data, _ := json.Marshal(env)
			jsonl.Write(append(data, '\n'))
		}
	}

	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("run it")}, tools.NewDispatcher(), emit, nil)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}

	if res.Text != "done" {
		t.Errorf("final text = %q, want %q", res.Text, "done")
	}
	if res.Usage.UncachedInput != 2 || res.Usage.CachedInput != 0 || res.Usage.Output != 3 {
		t.Errorf("usage = %+v, want 2 in / 3 out", res.Usage)
	}

	captured, hadTools := snapshot()
	if len(captured) != 2 {
		t.Fatalf("expected 2 requests, got %d", len(captured))
	}
	if !hadTools[0] || !hadTools[1] {
		t.Errorf("both requests should declare tools; got %v", hadTools)
	}

	// Second request must feed the tool result back in.
	found := false
	for _, m := range captured[1] {
		var msg struct {
			Role       string `json:"role"`
			ToolCallID string `json:"tool_call_id"`
			Content    string `json:"content"`
		}
		if err := json.Unmarshal(m, &msg); err != nil {
			t.Fatalf("unmarshal message: %v", err)
		}
		if msg.Role == "tool" && msg.ToolCallID == "call_1" && strings.Contains(msg.Content, "exit code: 0") {
			found = true
		}
	}
	if !found {
		t.Errorf("second request missing tool result; got %s", captured[1])
	}

	if !strings.Contains(text.String(), "shell") {
		t.Errorf("text view missing tool indicator; got:\n%s", text.String())
	}
	if !strings.Contains(jsonl.String(), `"type":"tool_call_delta"`) {
		t.Errorf("jsonl missing live tool_call_delta events; got:\n%s", jsonl.String())
	}
	if !strings.Contains(jsonl.String(), `"type":"tool_call"`) || !strings.Contains(jsonl.String(), `"kind":"tool_result"`) {
		t.Errorf("jsonl missing tool events; got:\n%s", jsonl.String())
	}
}

// TestRunTurnOnMessage commits each finalized message (assistant-with-calls,
// tool result, final reply) as it completes, in order.
func TestRunTurnOnMessage(t *testing.T) {
	srv, _ := toolServer(t)
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)

	var got []llm.ChatMessage
	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("run it")}, tools.NewDispatcher(), nil, func(m llm.ChatMessage) error {
		got = append(got, m)
		return nil
	})
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}

	var roles []string
	for _, m := range got {
		roles = append(roles, m.Role)
	}
	want := []string{"assistant", "tool", "assistant"}
	if len(roles) != len(want) {
		t.Fatalf("onMessage calls = %v, want %v", roles, want)
	}
	for i, w := range want {
		if roles[i] != w {
			t.Errorf("message[%d] role = %q, want %q", i, roles[i], w)
		}
	}
	// The first committed message carries the tool call AND the reasoning the
	// model streamed for that round (so a reload can render it).
	if len(got[0].ToolCalls) != 1 || got[0].ToolCalls[0].ID != "call_1" {
		t.Errorf("first committed message missing tool call; got %+v", got[0])
	}
	if !strings.Contains(got[0].Reasoning, "deciding to call the shell") {
		t.Errorf("first committed message missing streamed reasoning; got %+v", got[0])
	}
	// The tool result is keyed to that call.
	if got[1].Role != "tool" || got[1].ToolCallID != "call_1" {
		t.Errorf("tool result = %+v, want tool_call_id call_1", got[1])
	}
	// The final message is the plain answer, carrying its own reasoning.
	if got[2].Content != "done" || len(got[2].ToolCalls) != 0 {
		t.Errorf("final message = %+v, want content done", got[2])
	}
	if !strings.Contains(got[2].Reasoning, "wrapping up") {
		t.Errorf("final message missing reasoning; got %+v", got[2])
	}
	// onMessage output must match the assembled turn result.
	if !reflect.DeepEqual(got, res.History[1:]) {
		t.Errorf("onMessage order does not match turn history\ncommitted: %+v\nhistory:   %+v", got, res.History[1:])
	}
}

// chunkStream returns a fixed set of chunks, one per Read, so a test can assert
// that the agent emits one delta per chunk rather than a single buffered blob.
type chunkStream struct {
	chunks []string
	i      int
	off    int // bytes of chunks[i] already read
}

// Read serves the chunks in order, continuing inside a chunk that is larger
// than p: an implementation that jumped to the next chunk would truncate any
// payload over one read buffer.
func (s *chunkStream) Read(p []byte) (int, error) {
	for s.i < len(s.chunks) {
		n := copy(p, s.chunks[s.i][s.off:])
		s.off += n
		if s.off >= len(s.chunks[s.i]) {
			s.i++
			s.off = 0
		}
		if n > 0 {
			return n, nil
		}
	}
	return 0, io.EOF
}

func (s *chunkStream) Close() error { return nil }

// fakeToolProvider streams a fixed set of chunks as a tool's output.
type fakeToolProvider struct {
	chunks []string
}

func (p *fakeToolProvider) Defs() []llm.Tool { return tools.Defs() }

func (p *fakeToolProvider) Environment() string { return "" }

func (p *fakeToolProvider) Run(ctx context.Context, name string, args []byte) (io.ReadCloser, error) {
	return &chunkStream{chunks: p.chunks}, nil
}

// TestRunTurnStreamsToolResultChunks verifies a tool's output is emitted live as
// tool_result_delta chunks and then reconciled by a terminal tool_result with
// the full result, while the committed tool message stores the full result.
func TestRunTurnStreamsToolResultChunks(t *testing.T) {
	srv, _ := toolServer(t)
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)

	chunks := []string{"chunk one ", "chunk two ", "chunk three"}
	var got []api.Envelope
	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("run it")},
		&fakeToolProvider{chunks: chunks}, func(env api.Envelope) { got = append(got, env) }, nil)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}

	var streamed strings.Builder
	var deltas, terminals, starts int
	for _, env := range got {
		switch env.Kind {
		case api.KindToolResultDelta:
			deltas++
			streamed.WriteString(env.Delta)
		case api.KindToolResult:
			terminals++
			if env.Result != "chunk one chunk two chunk three" {
				t.Errorf("terminal result = %q, want full concatenation", env.Result)
			}
			// The terminal envelope carries server clocks and the arguments, so
			// the client can show a server-derived duration even if the start
			// signal was missed.
			if env.StartedAt <= 0 || env.FinishedAt < env.StartedAt {
				t.Errorf("terminal envelope timing = start %d finish %d, want start>0 and finish>=start", env.StartedAt, env.FinishedAt)
			}
			if env.Arguments == "" {
				t.Errorf("terminal envelope missing arguments")
			}
		case api.KindToolStarted:
			starts++
			if env.Name != "shell" || env.Arguments == "" || env.StartedAt <= 0 {
				t.Errorf("tool_started = name %q args %q started_at %d, want shell + args + start clock", env.Name, env.Arguments, env.StartedAt)
			}
		}
	}
	if deltas != len(chunks) {
		t.Errorf("tool_result_delta count = %d, want %d", deltas, len(chunks))
	}
	if streamed.String() != "chunk one chunk two chunk three" {
		t.Errorf("streamed deltas = %q, want full concatenation", streamed.String())
	}
	if terminals != 1 {
		t.Errorf("terminal tool_result count = %d, want 1", terminals)
	}
	if starts != 1 {
		t.Errorf("tool_started count = %d, want 1", starts)
	}

	// The committed history still stores the full result, plus the server
	// clocks so /view can render reload timing.
	var committed string
	var startedAt, finishedAt int64
	for _, m := range res.History {
		if m.Role == "tool" && m.ToolCallID == "call_1" {
			committed = m.Content
			startedAt = m.StartedAt
			finishedAt = m.FinishedAt
		}
	}
	if committed != "chunk one chunk two chunk three" {
		t.Errorf("committed tool result = %q, want full concatenation", committed)
	}
	if startedAt <= 0 || finishedAt < startedAt {
		t.Errorf("committed message timing = start %d finish %d, want start>0 and finish>=start", startedAt, finishedAt)
	}
}

// ctxStream is a tool-output stream that produces nothing until its context is
// cancelled, then returns EOF — simulating a long-running tool the user aborts.
type ctxStream struct {
	ctx context.Context
}

func (s *ctxStream) Read(p []byte) (int, error) {
	<-s.ctx.Done()
	return 0, io.EOF
}

func (s *ctxStream) Close() error { return nil }

// cancelProvider returns a stream that blocks until the run's context is
// cancelled, and records the stream so the test can observe when it ended.
type cancelProvider struct {
	stream *ctxStream
}

func (p *cancelProvider) Defs() []llm.Tool { return tools.Defs() }

func (p *cancelProvider) Environment() string { return "" }

func (p *cancelProvider) Run(ctx context.Context, name string, args []byte) (io.ReadCloser, error) {
	p.stream = &ctxStream{ctx: ctx}
	return p.stream, nil
}

// TestRunTurnCancelsRunningTool verifies the per-run cancellation hook: calling
// the cancel function a hook received stops the turn, emits a tool_cancelled
// envelope, and commits the partial tool result marked cancelled — instead of
// feeding it back to the model and looping.
func TestRunTurnCancelsRunningTool(t *testing.T) {
	srv, _ := toolServer(t) // first request asks for a tool call, then a reply
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)

	var mu sync.Mutex
	var got []api.Envelope
	var cancelFn func()
	p := &cancelProvider{}
	hooks := RunHooks{OnRunStarted: func(callID string, cancel func()) {
		mu.Lock()
		cancelFn = cancel
		mu.Unlock()
	}}

	done := make(chan error, 1)
	var res TurnResult
	go func() {
		r, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("run it")},
			p, func(env api.Envelope) { got = append(got, env) }, nil, hooks)
		res = r
		done <- err
	}()

	// Wait until the tool started and the cancel func is registered.
	deadline := time.Now().Add(5 * time.Second)
	for {
		mu.Lock()
		cf := cancelFn
		mu.Unlock()
		if cf != nil {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("cancel func never registered")
		}
		time.Sleep(10 * time.Millisecond)
	}

	cancelFn()
	select {
	case err := <-done:
		if !errors.Is(err, ErrToolCancelled) {
			t.Fatalf("RunTurn error = %v, want ErrToolCancelled", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("RunTurn did not return after cancel")
	}

	// The run was cancelled: a tool_cancelled envelope (terminal, like
	// tool_result) went out, not a tool_result.
	var sawStarted, sawCancelled bool
	for _, env := range got {
		if env.Kind == api.KindToolStarted {
			sawStarted = true
		}
		if env.Kind == api.KindToolCancelled {
			sawCancelled = true
			if env.ToolCallID != "call_1" || env.Name != "shell" {
				t.Errorf("tool_cancelled = %+v, want call_1/shell", env)
			}
			if env.StartedAt <= 0 || env.FinishedAt < env.StartedAt {
				t.Errorf("tool_cancelled timing = start %d finish %d, want start>0 and finish>=start", env.StartedAt, env.FinishedAt)
			}
		}
		if env.Kind == api.KindToolResult {
			t.Errorf("normal tool_result should not be emitted for a cancelled run")
		}
	}
	if !sawStarted {
		t.Errorf("missing tool_started envelope")
	}
	if !sawCancelled {
		t.Errorf("missing tool_cancelled envelope; got %+v", got)
	}

	// The committed history ends at the cancelled tool result (marked
	// cancelled), and no final plain reply was produced — the turn stopped.
	var toolMsg *llm.ChatMessage
	for i := range res.History {
		if res.History[i].Role == "tool" {
			toolMsg = &res.History[i]
		}
	}
	if toolMsg == nil || !toolMsg.Cancelled || toolMsg.ToolCallID != "call_1" {
		t.Fatalf("committed tool message = %+v, want cancelled tool result for call_1", toolMsg)
	}
	if res.Text != "" {
		t.Errorf("turn text = %q, want empty (turn was cancelled before a reply)", res.Text)
	}
}

// TestRunTurnCancelsSilentToolCommitsContent guards the empty-result trap: a
// tool killed before it produced any output (sleep, a silent build) would
// otherwise commit a role-"tool" message with empty content, and the next LLM
// turn (which receives that message) would be rejected by providers that
// require a content field on tool messages. The cancelled run must commit (and
// emit) an explicit marker instead.
func TestRunTurnCancelsSilentToolCommitsContent(t *testing.T) {
	srv, _ := toolServer(t) // first request asks for a tool call, then a reply
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)

	var mu sync.Mutex
	var got []api.Envelope
	var cancelFn func()
	p := &cancelProvider{}
	hooks := RunHooks{OnRunStarted: func(callID string, cancel func()) {
		mu.Lock()
		cancelFn = cancel
		mu.Unlock()
	}}

	done := make(chan error, 1)
	var res TurnResult
	go func() {
		r, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("run it")},
			p, func(env api.Envelope) { got = append(got, env) }, nil, hooks)
		res = r
		done <- err
	}()

	deadline := time.Now().Add(5 * time.Second)
	for {
		mu.Lock()
		cf := cancelFn
		mu.Unlock()
		if cf != nil {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("cancel func never registered")
		}
		time.Sleep(10 * time.Millisecond)
	}
	cancelFn()

	select {
	case err := <-done:
		if !errors.Is(err, ErrToolCancelled) {
			t.Fatalf("RunTurn error = %v, want ErrToolCancelled", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("RunTurn did not return after cancel")
	}

	// The committed tool message carries the "(cancelled)" marker so the next
	// turn's LLM request is well-formed (non-empty content).
	var toolMsg *llm.ChatMessage
	for i := range res.History {
		if res.History[i].Role == "tool" {
			toolMsg = &res.History[i]
		}
	}
	if toolMsg == nil {
		t.Fatalf("no committed tool message; history = %+v", res.History)
	}
	if !toolMsg.Cancelled {
		t.Errorf("committed tool message not marked cancelled: %+v", toolMsg)
	}
	if strings.TrimSpace(toolMsg.Content) == "" {
		t.Errorf("cancelled silent tool committed empty content %q; a tool message must carry content for the next turn", toolMsg.Content)
	}

	// The tool_cancelled envelope reconciles to the same marker.
	var sawCancelled bool
	for _, env := range got {
		if env.Kind == api.KindToolCancelled {
			sawCancelled = true
			if strings.TrimSpace(env.Result) == "" {
				t.Errorf("tool_cancelled envelope result = %q, want non-empty marker", env.Result)
			}
		}
	}
	if !sawCancelled {
		t.Errorf("missing tool_cancelled envelope; got %+v", got)
	}
}

// usageAfterFinishServer serves a plain reply in the OpenAI-compatible shape:
// usage arrives in a separate chunk AFTER the finish_reason chunk (with empty
// choices). When withDone is false it omits the [DONE] marker, exercising the
// EOF path that Final() must flush.
func usageAfterFinishServer(t *testing.T, withDone bool) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w,
			`data: {"choices":[{"delta":{"content":"done"},"finish_reason":null}]}`+"\n\n"+
				`data: {"choices":[{"delta":{},"finish_reason":"stop"}]}`+"\n\n"+
				`data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":3}}`+"\n\n")
		if withDone {
			fmt.Fprint(w, `data: [DONE]`+"\n")
		}
	}))
	return srv
}

// TestRunTurnUsageArrivesAfterFinishReason reproduces the exact bug: because
// the decoder stopped at finish_reason it never read the trailing usage chunk,
// so usage came back 0/0. After the fix the loop keeps reading to [DONE] and
// the separate usage chunk is captured.
func TestRunTurnUsageArrivesAfterFinishReason(t *testing.T) {
	srv := usageAfterFinishServer(t, true)
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)
	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("hi")}, tools.NewDispatcher(), nil, nil)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	if res.Text != "done" {
		t.Errorf("final text = %q, want %q", res.Text, "done")
	}
	if res.Usage.UncachedInput != 2 || res.Usage.CachedInput != 0 || res.Usage.Output != 3 {
		t.Errorf("usage = %+v, want 2 in / 3 out", res.Usage)
	}
}

// TestRunTurnUsageFlushedOnEOFWithoutDone covers a provider that closes the
// SSE stream after the usage chunk without a [DONE] marker: Final() must flush
// the terminal events (and the usage) so the turn still records its tokens.
func TestRunTurnUsageFlushedOnEOFWithoutDone(t *testing.T) {
	srv := usageAfterFinishServer(t, false) // no [DONE]: EOF path -> dec.Final()
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)
	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("hi")}, tools.NewDispatcher(), nil, nil)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	if res.Text != "done" {
		t.Errorf("final text = %q, want %q", res.Text, "done")
	}
	if res.Usage.UncachedInput != 2 || res.Usage.CachedInput != 0 || res.Usage.Output != 3 {
		t.Errorf("usage = %+v, want 2 in / 3 out (Final must flush the trailing usage chunk)", res.Usage)
	}
}

// TestRunTurnReportsEachQuery verifies the OnQuery hook fires once per model
// request, at the query's origin, with that request's usage. A tool-calling
// turn spans two queries: the tool call (the fixture sends no usage) and the
// final reply (usage 2/3). The summed turn usage still aggregates the same way.
func TestRunTurnReportsEachQuery(t *testing.T) {
	srv, _ := toolServer(t)
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)
	var mu sync.Mutex
	var queries []Query
	hooks := RunHooks{OnQuery: func(q Query) error {
		mu.Lock()
		defer mu.Unlock()
		queries = append(queries, q)
		return nil
	}}

	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("run it")}, tools.NewDispatcher(), nil, nil, hooks)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(queries) != 2 {
		t.Fatalf("OnQuery calls = %+v, want 2 (one per request)", queries)
	}
	if queries[0].Idx != 0 || queries[0].CachedInput != 0 || queries[0].UncachedInput != 0 || queries[0].Output != 0 || queries[0].Err != nil {
		t.Errorf("query 0 = %+v, want idx 0, no usage, no error", queries[0])
	}
	if queries[1].Idx != 1 || queries[1].CachedInput != 0 || queries[1].UncachedInput != 2 || queries[1].Output != 3 || queries[1].Err != nil {
		t.Errorf("query 1 = %+v, want idx 1, usage 2/3, no error", queries[1])
	}
	if res.Usage.UncachedInput != 2 || res.Usage.CachedInput != 0 || res.Usage.Output != 3 {
		t.Errorf("turn usage = %+v, want 2/3", res.Usage)
	}
}

// TestRunTurnReportsFailedQuery verifies OnQuery is called with the error when
// a request fails (e.g. a provider 400), so the failure is persisted at the
// query's origin rather than only surfacing on the turn_completed marker.
func TestRunTurnReportsFailedQuery(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":{"message":"boom"}}`, http.StatusBadRequest)
	}))
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)
	var mu sync.Mutex
	var queries []Query
	hooks := RunHooks{OnQuery: func(q Query) error {
		mu.Lock()
		defer mu.Unlock()
		queries = append(queries, q)
		return nil
	}}

	_, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("hi")}, tools.NewDispatcher(), nil, nil, hooks)
	if err == nil {
		t.Fatal("RunTurn returned nil error on a failed request")
	}

	mu.Lock()
	defer mu.Unlock()
	if len(queries) != 1 {
		t.Fatalf("OnQuery calls = %+v, want 1", queries)
	}
	if queries[0].Err == nil || !strings.Contains(queries[0].Err.Error(), "boom") {
		t.Errorf("query error = %v, want the provider's 'boom'", queries[0].Err)
	}
}

// cacheSplitServer serves a plain reply whose usage reports a cache split:
// prompt_tokens_details.cached_tokens = 7 of 10 prompt tokens were cache hits.
func cacheSplitServer(t *testing.T) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w,
			`data: {"choices":[{"delta":{"content":"done"},"finish_reason":null}]}`+"\n\n"+
				`data: {"choices":[{"delta":{},"finish_reason":"stop"}]}`+"\n\n"+
				`data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":7}}}`+"\n\n"+
				`data: [DONE]`+"\n")
	}))
	return srv
}

// TestRunTurnCarriesCacheSplit verifies the explicit CachedInput/UncachedInput
// split survives the whole agent loop: the codec parses it, the turn Usage sums
// it, and the OnQuery report persists it as the query's source of truth.
func TestRunTurnCarriesCacheSplit(t *testing.T) {
	srv := cacheSplitServer(t)
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)
	var queries []Query
	hooks := RunHooks{OnQuery: func(q Query) error {
		queries = append(queries, q)
		return nil
	}}
	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("hi")}, tools.NewDispatcher(), nil, nil, hooks)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	if res.Usage.CachedInput != 7 || res.Usage.UncachedInput != 3 || res.Usage.Output != 3 {
		t.Errorf("turn usage = %+v, want 7 cached + 3 miss in, 3 out", res.Usage)
	}
	if res.Usage.Input() != 10 {
		t.Errorf("derived total input = %d, want 10", res.Usage.Input())
	}
	if len(queries) != 1 {
		t.Fatalf("OnQuery calls = %+v, want 1", queries)
	}
	if q := queries[0]; q.CachedInput != 7 || q.UncachedInput != 3 || q.Output != 3 || q.Err != nil {
		t.Errorf("reported query = %+v, want 7 cached + 3 miss in, 3 out, no error", q)
	}
}

// envProvider wraps a Dispatcher and reports a fixed environment context, so a
// test can verify RunTurn injects the standing writing-style directive as the
// leading system message and the environment context right after it.
type envProvider struct {
	*tools.Dispatcher
	env string
}

func (p *envProvider) Environment() string { return p.env }

// TestRunTurnInjectsEnvironmentContext verifies every request leads with the
// plain-language writing-style directive, followed by the execution provider's
// environment context, both as system messages ahead of the history.
func TestRunTurnInjectsEnvironmentContext(t *testing.T) {
	srv, snapshot := toolServer(t)
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)
	provider := &envProvider{Dispatcher: tools.NewDispatcher(), env: "You are running on: linux/amd64\nWorking directory: /work"}

	_, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("run it")}, provider, nil, nil)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}

	captured, _ := snapshot()
	if len(captured) != 2 {
		t.Fatalf("expected 2 requests, got %d", len(captured))
	}
	for i, msgs := range captured {
		if len(msgs) < 3 {
			t.Fatalf("request %d has %d messages, want >= 3 (style + context + history)", i, len(msgs))
		}
		var style, env llm.ChatMessage
		if err := json.Unmarshal(msgs[0], &style); err != nil {
			t.Fatalf("unmarshal first message: %v", err)
		}
		if err := json.Unmarshal(msgs[1], &env); err != nil {
			t.Fatalf("unmarshal second message: %v", err)
		}
		if style.Role != "system" || !strings.Contains(style.Content, "plain language") {
			t.Errorf("request %d first message = %+v, want the writing-style directive", i, style)
		}
		if env.Role != "system" || !strings.Contains(env.Content, "/work") {
			t.Errorf("request %d second message = %+v, want the injected system context", i, env)
		}
	}
}

// TestRunTurnStopsMidStreamCommitsPartial verifies the Stop path for a stream
// cut off mid-generation: the turn's context is cancelled while the model is
// still producing text, so RunTurn commits the partial reply (marked
// interrupted) and ends with ErrTurnStopped — not a failure, and no tool
// launched.
func TestRunTurnStopsMidStreamCommitsPartial(t *testing.T) {
	// The server streams one content delta then holds the connection open
	// (no finish_reason, no [DONE]) until the client's request context is
	// cancelled — exactly a reply the user interrupts.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fl, _ := w.(http.Flusher)
		fmt.Fprint(w, `data: {"choices":[{"delta":{"content":"The answer is "},"finish_reason":null}]}`+"\n\n")
		if fl != nil {
			fl.Flush()
		}
		<-r.Context().Done()
	}))
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var mu sync.Mutex
	var committed []llm.ChatMessage
	var queries []Query
	var got []api.Envelope
	firstDelta := make(chan struct{}, 1)

	done := make(chan error, 1)
	var res TurnResult
	go func() {
		r, err := RunTurn(ctx, client, []llm.ChatMessage{llm.UserMessage("hi")},
			tools.NewDispatcher(),
			func(env api.Envelope) {
				mu.Lock()
				got = append(got, env)
				mu.Unlock()
				if env.Kind == api.KindLLM && env.Event != nil && env.Event.Type == codec.TypeMessageDelta {
					select {
					case firstDelta <- struct{}{}:
					default:
					}
				}
			},
			func(m llm.ChatMessage) error {
				committed = append(committed, m)
				return nil
			},
			RunHooks{OnQuery: func(q Query) error {
				queries = append(queries, q)
				return nil
			}})
		res = r
		done <- err
	}()

	// Wait until the partial text actually streamed, then stop the turn.
	select {
	case <-firstDelta:
	case <-time.After(5 * time.Second):
		t.Fatal("partial content never streamed")
	}
	cancel()

	select {
	case err := <-done:
		if !errors.Is(err, ErrTurnStopped) {
			t.Fatalf("RunTurn error = %v, want ErrTurnStopped", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("RunTurn did not return after stop")
	}

	// The partial reply is committed, marked interrupted, with no tool calls:
	// the model (and history) sees the reply was cut off, and the stop never
	// launched a tool.
	if len(committed) != 1 {
		t.Fatalf("committed messages = %+v, want exactly the partial assistant reply", committed)
	}
	m := committed[0]
	if m.Role != "assistant" {
		t.Fatalf("committed message role = %q, want assistant", m.Role)
	}
	want := "The answer is\n\n" + interruptedMarker
	if m.Content != want {
		t.Errorf("committed partial = %q, want %q", m.Content, want)
	}
	if len(m.ToolCalls) != 0 {
		t.Errorf("committed partial carries tool calls = %+v, want none (a stop must not launch tools)", m.ToolCalls)
	}
	if res.Text != want {
		t.Errorf("res.Text = %q, want %q", res.Text, want)
	}

	// Exactly one query: the stopped request (zero usage, the fake server sent
	// no usage chunk).
	if len(queries) != 1 || !queries[0].Stopped || queries[0].Err != nil {
		t.Errorf("queries = %+v, want one stopped query with no error", queries)
	}

	// No tool ever started (no tool_started/tool_result envelopes).
	for _, env := range got {
		if env.Kind == api.KindToolStarted || env.Kind == api.KindToolResult {
			t.Errorf("tool envelope after stop: %+v", env)
		}
	}
}

// TestRunTurnStopsMidStreamNoPartial verifies the Stop path when the stream is
// cut off before any content arrived: nothing meaningful to commit, so the turn
// ends with just a stopped query (zero usage) and no message.
func TestRunTurnStopsMidStreamNoPartial(t *testing.T) {
	reqSeen := make(chan struct{}, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fl, _ := w.(http.Flusher)
		if fl != nil {
			fl.Flush()
		}
		select {
		case reqSeen <- struct{}{}:
		default:
		}
		<-r.Context().Done()
	}))
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var committed []llm.ChatMessage
	var queries []Query

	done := make(chan error, 1)
	go func() {
		_, err := RunTurn(ctx, client, []llm.ChatMessage{llm.UserMessage("hi")},
			tools.NewDispatcher(), nil,
			func(m llm.ChatMessage) error {
				committed = append(committed, m)
				return nil
			},
			RunHooks{OnQuery: func(q Query) error {
				queries = append(queries, q)
				return nil
			}})
		done <- err
	}()

	select {
	case <-reqSeen:
	case <-time.After(5 * time.Second):
		t.Fatal("request never reached the server")
	}
	cancel()

	select {
	case err := <-done:
		if !errors.Is(err, ErrTurnStopped) {
			t.Fatalf("RunTurn error = %v, want ErrTurnStopped", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("RunTurn did not return after stop")
	}

	if len(committed) != 0 {
		t.Errorf("committed = %+v, want nothing (no partial content to commit)", committed)
	}
	if len(queries) != 1 || !queries[0].Stopped {
		t.Errorf("queries = %+v, want one stopped query", queries)
	}
}

// TestRunTurnStopDuringToolIsTurnStopped verifies the Stop path while a tool is
// running: cancelling the turn's context (not the per-call cancel func) must
// end the turn with ErrTurnStopped — distinct from the per-tool Cancel, which
// still returns ErrToolCancelled (see TestRunTurnCancelsRunningTool).
func TestRunTurnStopDuringToolIsTurnStopped(t *testing.T) {
	srv, _ := toolServer(t) // first request asks for a tool call
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var mu sync.Mutex
	var got []api.Envelope
	var committed []llm.ChatMessage
	var queries []Query
	toolStarted := make(chan struct{}, 1)

	p := &cancelProvider{}
	hooks := RunHooks{
		OnRunStarted: func(callID string, _ func()) {
			select {
			case toolStarted <- struct{}{}:
			default:
			}
		},
		OnQuery: func(q Query) error {
			queries = append(queries, q)
			return nil
		},
	}

	done := make(chan error, 1)
	go func() {
		_, err := RunTurn(ctx, client, []llm.ChatMessage{llm.UserMessage("run it")},
			p, func(env api.Envelope) {
				mu.Lock()
				got = append(got, env)
				mu.Unlock()
			},
			func(m llm.ChatMessage) error {
				committed = append(committed, m)
				return nil
			},
			hooks)
		done <- err
	}()

	// Wait until the tool is running, then stop the whole turn.
	select {
	case <-toolStarted:
	case <-time.After(5 * time.Second):
		t.Fatal("tool never started")
	}
	cancel()

	select {
	case err := <-done:
		if !errors.Is(err, ErrTurnStopped) {
			t.Fatalf("RunTurn error = %v, want ErrTurnStopped (not ErrToolCancelled)", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("RunTurn did not return after stop")
	}

	// The cancelled tool envelope went out (terminal, like tool_result), and
	// the committed history ends at the cancelled tool result.
	var sawStarted, sawCancelled bool
	for _, env := range got {
		switch env.Kind {
		case api.KindToolStarted:
			sawStarted = true
		case api.KindToolCancelled:
			sawCancelled = true
		case api.KindToolResult:
			t.Errorf("normal tool_result emitted for a stopped run: %+v", env)
		}
	}
	if !sawStarted || !sawCancelled {
		t.Errorf("envelopes missing started/cancelled: got %+v", got)
	}
	var toolMsg *llm.ChatMessage
	for i := range committed {
		if committed[i].Role == "tool" {
			toolMsg = &committed[i]
		}
	}
	if toolMsg == nil || !toolMsg.Cancelled {
		t.Fatalf("committed = %+v, want a cancelled tool message", committed)
	}

	// Queries: the tool-call request succeeded (idx 0), then the stopped
	// request that never ran (idx 1) marks the turn stopped.
	if len(queries) != 2 || queries[0].Stopped || !queries[1].Stopped {
		t.Errorf("queries = %+v, want [success, stopped]", queries)
	}
}

// TestRunTurnStopsAfterToolWithNoPartial verifies a stop that lands after a
// tool finished but before the next model request produced anything: the tool
// result stays committed, nothing new is committed, and the turn ends stopped.
func TestRunTurnStopsAfterToolWithNoPartial(t *testing.T) {
	var mu sync.Mutex
	n := 0
	reqSeen := make(chan struct{}, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		n++
		call := n
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		if call == 1 {
			fmt.Fprint(w,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"shell","arguments":"{\"command\":\"echo hi\",\"porter_action_description\":\"test the shell\",\"porter_timeout_seconds\":30}"}}]},"finish_reason":"tool_calls"}]}`+"\n\n"+
					`data: [DONE]`+"\n")
			return
		}
		// Second request: hold the stream open (no content, no finish_reason);
		// the stop must end the turn here with nothing new committed.
		fl, _ := w.(http.Flusher)
		if fl != nil {
			fl.Flush()
		}
		select {
		case reqSeen <- struct{}{}:
		default:
		}
		<-r.Context().Done()
	}))
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var committed []llm.ChatMessage
	var queries []Query

	done := make(chan error, 1)
	go func() {
		_, err := RunTurn(ctx, client, []llm.ChatMessage{llm.UserMessage("run it")},
			tools.NewDispatcher(), nil,
			func(m llm.ChatMessage) error {
				committed = append(committed, m)
				return nil
			},
			RunHooks{OnQuery: func(q Query) error {
				queries = append(queries, q)
				return nil
			}})
		done <- err
	}()

	select {
	case <-reqSeen:
	case <-time.After(5 * time.Second):
		t.Fatal("second request never reached the server")
	}
	cancel()

	select {
	case err := <-done:
		if !errors.Is(err, ErrTurnStopped) {
			t.Fatalf("RunTurn error = %v, want ErrTurnStopped", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("RunTurn did not return after stop")
	}

	// History committed during the turn: assistant-with-tool-call then the tool
	// result — and nothing new from the held request (the user message is input
	// history, not committed via onMessage).
	if len(committed) != 2 {
		t.Fatalf("committed = %+v, want assistant + tool result only", committed)
	}
	if committed[0].Role != "assistant" || len(committed[0].ToolCalls) != 1 {
		t.Errorf("first committed = %+v, want the assistant tool-call message", committed[0])
	}
	if committed[1].Role != "tool" {
		t.Errorf("last committed = %+v, want the tool result", committed[1])
	}
	if len(queries) != 2 || queries[0].Stopped || !queries[1].Stopped {
		t.Errorf("queries = %+v, want [tool-call request success, stopped]", queries)
	}
}

// bigOutputProvider streams a fixed tool output larger than the model-view
// head+tail budget, so the tests can verify the model sees a truncated slice
// while history/emit carry the full output.
type bigOutputProvider struct {
	content string
}

func (p *bigOutputProvider) Defs() []llm.Tool    { return tools.Defs() }
func (p *bigOutputProvider) Environment() string { return "" }
func (p *bigOutputProvider) Run(ctx context.Context, name string, args []byte) (io.ReadCloser, error) {
	if name != "shell" {
		return nil, fmt.Errorf("unknown tool: %q", name)
	}
	return &stringStreamRC{strings.NewReader(p.content)}, nil
}

// stringStreamRC is an io.ReadCloser over an in-memory string.
type stringStreamRC struct{ *strings.Reader }

func (s *stringStreamRC) Close() error { return nil }

// recallLLMServer serves three requests: shell (call_1), recall_tool_output (call_2)
// of call_1, then a plain reply. It captures each request's messages, tools, and
// the declared tool names (so the test can assert recall_tool_output is exposed).
func recallLLMServer(t *testing.T) (*httptest.Server, func() ([][]json.RawMessage, []bool, [][]string)) {
	t.Helper()
	var mu sync.Mutex
	var captured [][]json.RawMessage
	var hadTools []bool
	var toolNames [][]string

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []json.RawMessage `json:"messages"`
			Tools    []json.RawMessage `json:"tools"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode request: %v", err)
		}
		mu.Lock()
		captured = append(captured, req.Messages)
		hadTools = append(hadTools, len(req.Tools) > 0)
		names := make([]string, 0, len(req.Tools))
		for _, t := range req.Tools {
			var f struct {
				Function struct {
					Name string `json:"name"`
				} `json:"function"`
			}
			if err := json.Unmarshal(t, &f); err == nil && f.Function.Name != "" {
				names = append(names, f.Function.Name)
			}
		}
		toolNames = append(toolNames, names)
		n := len(captured)
		mu.Unlock()

		w.Header().Set("Content-Type", "text/event-stream")
		switch n {
		case 1:
			fmt.Fprintf(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"shell","arguments":"{\"command\":\"cat big\",\"porter_action_description\":\"read the big file\",\"porter_timeout_seconds\":30}"}}]},"finish_reason":"tool_calls"}]}`+"\n\n"+`data: [DONE]`+"\n")
		case 2:
			fmt.Fprintf(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_2","type":"function","function":{"name":"recall_tool_output","arguments":"{\"call_id\":\"call_1\",\"offset\":%d,\"max_bytes\":1000,\"porter_action_description\":\"read more of the big output\",\"porter_timeout_seconds\":30}"}}]},"finish_reason":"tool_calls"}]}`+"\n\n"+`data: [DONE]`+"\n", recall.HeadBytes)
		default:
			fmt.Fprintf(w, `data: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":3}}`+"\n\n"+`data: [DONE]`+"\n")
		}
	}))
	return srv, func() ([][]json.RawMessage, []bool, [][]string) {
		mu.Lock()
		defer mu.Unlock()
		return captured, hadTools, toolNames
	}
}

// bigContent builds a deterministic over-budget output: head 'h's, 1000 'm's
// in the middle, tail 't's, and the shell exit line.
func bigContent() string {
	return strings.Repeat("h", recall.HeadBytes) + strings.Repeat("m", 1000) + strings.Repeat("t", recall.TailBytes) + "\nexit code: 0\n"
}

// toolMsg extracts a role-"tool" message from a captured request by call id.
func toolMsg(t *testing.T, msgs []json.RawMessage, callID string) (string, bool) {
	t.Helper()
	for _, raw := range msgs {
		var m struct {
			Role       string `json:"role"`
			ToolCallID string `json:"tool_call_id"`
			Content    string `json:"content"`
		}
		if err := json.Unmarshal(raw, &m); err != nil {
			t.Fatalf("unmarshal captured message: %v", err)
		}
		if m.Role == "tool" && m.ToolCallID == callID {
			return m.Content, true
		}
	}
	return "", false
}

// TestRunTurnTruncatesModelViewAndServesReadOutput is the end-to-end story:
// the model sees the shell result truncated to head+tail, calls recall_tool_output,
// the model's next request carries the full window in its context, while the
// bus and committed history get a short placeholder (no window duplication),
// and the metadata never leaks into the LLM payload.
func TestRunTurnTruncatesModelViewAndServesReadOutput(t *testing.T) {
	srv, snapshot := recallLLMServer(t)
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)

	var got []api.Envelope
	var committed []llm.ChatMessage
	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("run it")},
		&bigOutputProvider{content: bigContent()},
		func(env api.Envelope) { got = append(got, env) },
		func(m llm.ChatMessage) error { committed = append(committed, m); return nil })
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	if res.Text != "done" {
		t.Errorf("final text = %q, want done", res.Text)
	}

	captured, hadTools, toolNames := snapshot()
	if len(captured) != 3 {
		t.Fatalf("expected 3 requests, got %d", len(captured))
	}
	for i := range hadTools {
		if !hadTools[i] {
			t.Errorf("request %d should declare tools (recall_tool_output is always exposed)", i)
		}
		// recall_tool_output is always declared, alongside the provider's tools.
		found := false
		for _, name := range toolNames[i] {
			if name == "recall_tool_output" {
				found = true
			}
		}
		if !found {
			t.Errorf("request %d tools = %v, missing recall_tool_output", i, toolNames[i])
		}
	}

	// Request 2 is the model's view after the shell result: truncated.
	shellView, ok := toolMsg(t, captured[1], "call_1")
	if !ok {
		t.Fatalf("request 2 missing shell tool message")
	}
	if !strings.Contains(shellView, "[tool output:") {
		t.Errorf("model view of shell result not truncated:\n%.200s", shellView)
	}
	if strings.Contains(shellView, strings.Repeat("m", 1000)) {
		t.Errorf("model view must omit the middle bytes")
	}
	if !strings.HasSuffix(shellView, "exit code: 0\n") {
		t.Errorf("model view must keep the tail exit line")
	}

	// The tool_output metadata must never reach the LLM payload (json:"-"). The
	// model-facing recall_tool_output tool name legitimately contains that
	// substring, so match the JSON field (which would only appear if the
	// metadata were serialized) rather than the bare word.
	for _, raw := range captured[1] {
		if strings.Contains(string(raw), `"tool_output":`) {
			t.Errorf("tool_output metadata leaked into the LLM request: %s", raw)
		}
	}

	// Request 3 is the model's view after recall_tool_output: the full window.
	windowView, ok := toolMsg(t, captured[2], "call_2")
	if !ok {
		t.Fatalf("request 3 missing recall_tool_output tool message")
	}
	if !strings.Contains(windowView, "[recall: recall_tool_output") {
		t.Errorf("recall_tool_output view missing recall header:\n%.120s", windowView)
	}
	if !strings.Contains(windowView, strings.Repeat("m", 1000)) {
		t.Errorf("model must see the full window bytes in its context")
	}

	// The committed history (res.History) holds the full shell output AND the
	// full recall_tool_output window (the model's next-turn source of truth).
	var committedShell, committedWindow string
	for _, m := range res.History {
		switch m.ToolCallID {
		case "call_1":
			committedShell = m.Content
		case "call_2":
			committedWindow = m.Content
		}
	}
	if !strings.Contains(committedShell, strings.Repeat("m", 1000)) {
		t.Errorf("history must hold the full shell output")
	}
	if !strings.Contains(committedWindow, strings.Repeat("m", 1000)) {
		t.Errorf("history must hold the full recall_tool_output window")
	}

	// The bus gets the full shell result with truncation metadata, and the
	// recall_tool_output result as a placeholder with recall metadata.
	var sawShellResult, sawRecallResult bool
	for _, env := range got {
		if env.Kind != api.KindToolResult {
			continue
		}
		switch env.ToolCallID {
		case "call_1":
			sawShellResult = true
			if env.Result != bigContent() {
				t.Errorf("bus shell result must be the full output")
			}
			if env.ToolOutput == nil || !env.ToolOutput.Truncated || env.ToolOutput.TotalBytes != len(bigContent()) {
				t.Errorf("bus shell result metadata = %+v, want truncated with total bytes", env.ToolOutput)
			}
		case "call_2":
			sawRecallResult = true
			if strings.Contains(env.Result, strings.Repeat("m", 1000)) {
				t.Errorf("bus recall_tool_output result must be a placeholder, not the window")
			}
			if !strings.Contains(env.Result, "[recall:") {
				t.Errorf("bus recall_tool_output result missing recall notice: %q", env.Result)
			}
			if env.ToolOutput == nil || !env.ToolOutput.Recall || env.ToolOutput.SourceCallID != "call_1" {
				t.Errorf("bus recall_tool_output metadata = %+v, want recall of call_1", env.ToolOutput)
			}
		}
	}
	if !sawShellResult {
		t.Errorf("bus missing shell tool_result")
	}
	if !sawRecallResult {
		t.Errorf("bus missing recall_tool_output tool_result")
	}

	// The persisted/committed recall_tool_output message is the placeholder (onMessage
	// got it), never the window — the no-duplication requirement.
	var committedRecall string
	for _, m := range committed {
		if m.Role == "tool" && m.ToolCallID == "call_2" {
			committedRecall = m.Content
		}
	}
	if committedRecall == "" {
		t.Fatalf("onMessage never committed the recall_tool_output result")
	}
	if strings.Contains(committedRecall, strings.Repeat("m", 1000)) {
		t.Errorf("committed recall_tool_output result must be a placeholder, not the window")
	}
	if !strings.Contains(committedRecall, "[recall:") {
		t.Errorf("committed recall_tool_output result missing recall notice: %q", committedRecall)
	}
}

// TestRunTurnReadOutputUnknownCallID verifies a bad recall_tool_output call is
// surfaced to the model as an error and does not end the turn.
// TestRunTurnReadOutputUnknownCallID verifies a bad recall_tool_output call is
// surfaced to the model as an error and does not end the turn.
func TestRunTurnReadOutputUnknownCallID(t *testing.T) {
	var mu sync.Mutex
	var reqCount int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []json.RawMessage `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		mu.Lock()
		reqCount++
		n := reqCount
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		switch n {
		case 1:
			fmt.Fprintf(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"shell","arguments":"{\"command\":\"echo hi\",\"porter_action_description\":\"test the shell\",\"porter_timeout_seconds\":30}"}}]},"finish_reason":"tool_calls"}]}`+"\n\n"+`data: [DONE]`+"\n")
		case 2:
			fmt.Fprintf(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_2","type":"function","function":{"name":"recall_tool_output","arguments":"{\"call_id\":\"nope\",\"porter_action_description\":\"load a bogus output\",\"porter_timeout_seconds\":30}"}}]},"finish_reason":"tool_calls"}]}`+"\n\n"+`data: [DONE]`+"\n")
		default:
			fmt.Fprintf(w, `data: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]}`+"\n\n"+`data: [DONE]`+"\n")
		}
	}))
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)
	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("run it")},
		&fakeToolProvider{chunks: []string{"hi\nexit code: 0\n"}}, nil, nil)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	if res.Text != "done" {
		t.Errorf("final text = %q, want done (a bad recall_tool_output must not end the turn)", res.Text)
	}
	// The recall_tool_output error is committed so the model sees it.
	var sawErr bool
	for _, m := range res.History {
		if m.Role == "tool" && m.ToolCallID == "call_2" {
			sawErr = strings.Contains(m.Content, "unknown call_id \"nope\"")
		}
	}
	if !sawErr {
		t.Errorf("recall_tool_output error not committed to history")
	}
}

// TestRunTurnFlagsRepeatedIdenticalFailure makes the model submit the exact
// same failing tool call twice in a row: the second failure must carry a hint
// that the call already failed, so the loop stops silently burning
// round-trips on the same mistake.
func TestRunTurnFlagsRepeatedIdenticalFailure(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []json.RawMessage `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		w.Header().Set("Content-Type", "text/event-stream")
		// Count how many assistant tool-calls the model has already made by
		// scanning the messages it received.
		prior := 0
		for _, m := range req.Messages {
			var msg struct {
				Role      string `json:"role"`
				ToolCalls []struct {
					ID string `json:"id"`
				} `json:"tool_calls"`
			}
			_ = json.Unmarshal(m, &msg)
			if msg.Role == "assistant" {
				prior += len(msg.ToolCalls)
			}
		}
		switch prior {
		case 0:
			// First turn: call shell with an empty command, which fails to start.
			fmt.Fprintf(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"shell","arguments":"{\"command\":\"\",\"porter_action_description\":\"run an empty command on purpose\",\"porter_timeout_seconds\":30}"}}]},"finish_reason":"tool_calls"}]}`+"\n\n"+`data: [DONE]`+"\n")
		case 1:
			// Second turn: the model re-issues the identical call.
			fmt.Fprintf(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_2","type":"function","function":{"name":"shell","arguments":"{\"command\":\"\",\"porter_action_description\":\"run an empty command on purpose\",\"porter_timeout_seconds\":30}"}}]},"finish_reason":"tool_calls"}]}`+"\n\n"+`data: [DONE]`+"\n")
		default:
			fmt.Fprintf(w, `data: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]}`+"\n\n"+`data: [DONE]`+"\n")
		}
	}))
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)

	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("run it")}, tools.NewDispatcher(), nil, nil)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	if res.Text != "done" {
		t.Errorf("final text = %q, want done", res.Text)
	}

	var toolResults []string
	for _, m := range res.History {
		if m.Role == "tool" {
			toolResults = append(toolResults, m.Content)
		}
	}
	if len(toolResults) != 2 {
		t.Fatalf("tool results = %d, want 2", len(toolResults))
	}
	first, second := toolResults[0], toolResults[1]
	if !strings.Contains(first, "error: shell command is empty") {
		t.Errorf("first result = %q, want the start error", first)
	}
	if !strings.Contains(second, "error: shell command is empty") {
		t.Errorf("second result = %q, want the start error", second)
	}
	if !strings.Contains(second, "this exact tool call already failed earlier in this turn") {
		t.Errorf("second result should flag the repeated identical call: %q", second)
	}
	if strings.Contains(first, "already failed earlier") {
		t.Errorf("first failure must not carry the repeat note: %q", first)
	}
}

// TestRunTurnBlocksRepeatedIdenticalFailure sends the same failing tool call
// four times: the first is a plain error, the second carries the "already
// failed" hint, the third carries the block directive, and the fourth is never
// executed — the loop commits the block as its result instead of running the
// tool again, so a runaway loop caps at repeatCapAt executions.
func TestRunTurnBlocksRepeatedIdenticalFailure(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []json.RawMessage `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		w.Header().Set("Content-Type", "text/event-stream")
		prior := 0
		for _, m := range req.Messages {
			var msg struct {
				Role      string `json:"role"`
				ToolCalls []struct {
					ID string `json:"id"`
				} `json:"tool_calls"`
			}
			_ = json.Unmarshal(m, &msg)
			if msg.Role == "assistant" {
				prior += len(msg.ToolCalls)
			}
		}
		switch {
		case prior < 4:
			callID := fmt.Sprintf("call_%d", prior+1)
			fmt.Fprintf(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":%q,"type":"function","function":{"name":"shell","arguments":"{\"command\":\"\",\"porter_action_description\":\"run an empty command on purpose\",\"porter_timeout_seconds\":30}"}}]},"finish_reason":"tool_calls"}]}`+"\n\n"+`data: [DONE]`+"\n", callID)
		default:
			fmt.Fprintf(w, `data: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]}`+"\n\n"+`data: [DONE]`+"\n")
		}
	}))
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)

	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("run it")}, tools.NewDispatcher(), nil, nil)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	if res.Text != "done" {
		t.Errorf("final text = %q, want done", res.Text)
	}

	var toolResults []string
	for _, m := range res.History {
		if m.Role == "tool" {
			toolResults = append(toolResults, m.Content)
		}
	}
	if len(toolResults) != 4 {
		t.Fatalf("tool results = %d, want 4 (3 failures + 1 block)", len(toolResults))
	}
	if strings.Contains(toolResults[0], "already failed") {
		t.Errorf("first failure must not carry the repeat note: %q", toolResults[0])
	}
	if !strings.Contains(toolResults[1], "already failed earlier in this turn") {
		t.Errorf("second failure should carry the repeat hint: %q", toolResults[1])
	}
	if !strings.Contains(toolResults[2], "is blocked") {
		t.Errorf("third failure should carry the block directive: %q", toolResults[2])
	}
	if !strings.Contains(toolResults[3], "is blocked") || strings.Contains(toolResults[3], "shell command is empty") {
		t.Errorf("fourth result should be the block, not another run of the tool: %q", toolResults[3])
	}
}

// repliedHeaderServer serves one plain reply whose content opens with a
// hallucinated "[replied ...]" header, streamed across several deltas (so the
// header is split at delta boundaries, like a real stream). The optional
// second chunk lets a test interleave real content after the header.
func repliedHeaderServer(t *testing.T, chunks ...string) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for i, c := range chunks {
			finish := ""
			if i == len(chunks)-1 {
				finish = `,"finish_reason":"stop"`
			} else {
				finish = `,"finish_reason":null`
			}
			fmt.Fprintf(w, `data: {"choices":[{"delta":{"content":%s}%s}]}`+"\n\n", jsonStr(c), finish)
		}
		fmt.Fprint(w, `data: [DONE]`+"\n")
	}))
	return srv
}

// jsonStr renders s as a JSON string literal for embedding in the SSE fixture.
func jsonStr(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}

// TestRunTurnScrubsRepliedHeader covers the imitation bug end to end: the
// model streams a "[replied ...]" header (split across deltas, followed by a
// blank line and the real reply). The header must not reach the committed
// history, the final text, or any live event; the real reply must survive
// intact. Because the note porter prepends to assistant history is never
// stored, a stored header is always a model copy — the scrub is safe.
func TestRunTurnScrubsRepliedHeader(t *testing.T) {
	chunks := []string{
		"[replied 2026-09-04 19:06:23 ",
		"UTC, took 2.2s]",
		"\n\nSure, here's the answer.",
	}
	srv := repliedHeaderServer(t, chunks...)
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)
	var live bytes.Buffer
	emit := func(env api.Envelope) {
		if env.Kind == api.KindLLM && env.Event != nil {
			Render(&live, false)(*env.Event)
		}
	}
	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("hi")}, tools.NewDispatcher(), emit, nil)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}

	want := "Sure, here's the answer."
	if res.Text != want {
		t.Errorf("final text = %q, want %q", res.Text, want)
	}
	last := res.History[len(res.History)-1]
	if last.Role != "assistant" || last.Content != want {
		t.Errorf("committed assistant content = %q, want %q", last.Content, want)
	}
	if strings.Contains(live.String(), "[replied") {
		t.Errorf("live stream showed the header: %q", live.String())
	}
	if live.String() != want {
		t.Errorf("live stream text = %q, want %q (header must not flash)", live.String(), want)
	}
}

// TestRunTurnKeepsProseThatStartsLikeTheNote: only porter's exact note shape is
// stripped. A reply that opens with "[replied to ...]" (real prose that merely
// shares the first word) must pass through untouched, stored and live.
func TestRunTurnKeepsProseThatStartsLikeTheNote(t *testing.T) {
	prose := "[replied to your earlier message] Yes, done."
	srv := repliedHeaderServer(t, prose)
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)
	var live bytes.Buffer
	emit := func(env api.Envelope) {
		if env.Kind == api.KindLLM && env.Event != nil {
			Render(&live, false)(*env.Event)
		}
	}
	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("hi")}, tools.NewDispatcher(), emit, nil)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	if res.Text != prose {
		t.Errorf("final text = %q, want %q unchanged", res.Text, prose)
	}
	last := res.History[len(res.History)-1]
	if last.Content != prose {
		t.Errorf("committed content = %q, want %q", last.Content, prose)
	}
	if live.String() != prose {
		t.Errorf("live text = %q, want %q", live.String(), prose)
	}
}

// TestRunTurnScrubsHeaderOnlyReply: a reply that is nothing but the
// hallucinated header commits as empty content rather than storing the junk.
func TestRunTurnScrubsHeaderOnlyReply(t *testing.T) {
	srv := repliedHeaderServer(t, "[replied 2026-09-04 19:06:23 UTC, took 2.2s]")
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)
	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("hi")}, tools.NewDispatcher(), nil, nil)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	if res.Text != "" {
		t.Errorf("final text = %q, want empty (header-only reply scrubbed)", res.Text)
	}
	for _, m := range res.History {
		if strings.Contains(m.Content, "[replied") {
			t.Errorf("history stored a header: %q", m.Content)
		}
	}
}

// contractlessServer streams a shell call whose arguments omit porter's two
// required contract fields (porter_action_description and
// porter_timeout_seconds), then replies plainly on the next request — so a
// test can observe the agent rejecting the call and continuing the turn.
func contractlessServer(t *testing.T) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		var req struct {
			Messages []json.RawMessage `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode request: %v", err)
		}
		// Count how many turns this stream has served by inspecting the last
		// message's role.
		if lastRole(t, req.Messages) != "tool" {
			// First request: ask for a contract-less tool call.
			fmt.Fprintf(w,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"shell","arguments":"{\"command\":\"echo hi\"}"}}]},"finish_reason":"tool_calls"}]}`+"\n\n"+
					`data: [DONE]`+"\n")
			return
		}
		// Second request: the rejection was fed back; reply plainly.
		fmt.Fprintf(w,
			`data: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}`+"\n\n"+
				`data: [DONE]`+"\n")
	}))
}

// lastRole reports the role of the last message in a captured request, skipping
// the plain-language reminder the model view closes every request with
// (humanize.ReplyReminder). A fake provider counts the turns it has served by
// that role, so the reminder has to be invisible to it: it is model-view text,
// not part of the conversation being scripted.
func lastRole(t *testing.T, raw []json.RawMessage) string {
	t.Helper()
	for i := len(raw) - 1; i >= 0; i-- {
		var m struct {
			Role string `json:"role"`
		}
		if err := json.Unmarshal(raw[i], &m); err != nil {
			continue
		}
		if m.Role == "user" && bytes.Contains(raw[i], []byte(humanize.ReplyReminder)) {
			continue
		}
		return m.Role
	}
	return ""
}

// TestRunTurnRejectsContractlessCall verifies a tool call that omits the
// required porter contract fields never runs: the agent commits a rejection
// that names the missing field and the turn continues, so the model sees the
// error and can retry.
func TestRunTurnRejectsContractlessCall(t *testing.T) {
	srv := contractlessServer(t)
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)
	var got []api.Envelope
	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("run it")}, tools.NewDispatcher(), func(env api.Envelope) { got = append(got, env) }, nil)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	if res.Text != "done" {
		t.Errorf("final text = %q, want %q (the turn must continue after a rejection)", res.Text, "done")
	}

	// The rejection is committed as the tool result: it names the missing
	// field and tells the model to retry. The tool never started.
	var rejection string
	for _, m := range res.History {
		if m.Role == "tool" && m.ToolCallID == "call_1" {
			rejection = m.Content
		}
	}
	if !strings.Contains(rejection, "porter_action_description") || !strings.Contains(rejection, "call the tool again") {
		t.Errorf("tool result = %q, want a rejection naming porter_action_description", rejection)
	}
	for _, env := range got {
		switch env.Kind {
		case api.KindToolStarted:
			t.Errorf("contract-less call must not start a tool; got tool_started %+v", env)
		case api.KindToolResult:
			if !strings.Contains(env.Result, "porter_action_description") {
				t.Errorf("tool_result = %q, want the rejection error", env.Result)
			}
		}
	}
}

// timeoutServer streams one shell call that will exceed its declared
// porter_timeout_seconds, then replies plainly — so a test can observe the
// agent timing the run out and continuing the turn.
func timeoutServer(t *testing.T) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		var req struct {
			Messages []json.RawMessage `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode request: %v", err)
		}
		if lastRole(t, req.Messages) != "tool" {
			fmt.Fprintf(w,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"shell","arguments":"{\"command\":\"sleep 30\",\"porter_action_description\":\"time out on purpose\",\"porter_timeout_seconds\":1}"}}]},"finish_reason":"tool_calls"}]}`+"\n\n"+
					`data: [DONE]`+"\n")
			return
		}
		fmt.Fprintf(w,
			`data: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}`+"\n\n"+
				`data: [DONE]`+"\n")
	}))
}

// TestRunTurnTimesOutTool verifies a call whose run exceeds its
// porter_timeout_seconds deadline is reported as a timed-out result — not a
// cancel: the partial is committed marked timed out with a marker in its
// content, and the turn continues so the model sees the timeout and can
// retry.
func TestRunTurnTimesOutTool(t *testing.T) {
	srv := timeoutServer(t)
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)
	var got []api.Envelope
	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("run it")}, &cancelProvider{}, func(env api.Envelope) { got = append(got, env) }, nil)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	if res.Text != "done" {
		t.Errorf("final text = %q, want %q (the turn must continue after a timeout)", res.Text, "done")
	}

	var sawResult, sawCancelled, sawStarted bool
	var resultEnv api.Envelope
	for _, env := range got {
		switch env.Kind {
		case api.KindToolStarted:
			sawStarted = true
		case api.KindToolCancelled:
			sawCancelled = true
		case api.KindToolResult:
			sawResult = true
			resultEnv = env
		}
	}
	if !sawStarted {
		t.Errorf("missing tool_started envelope")
	}
	if sawCancelled {
		t.Errorf("a timeout is not a user cancel; got tool_cancelled envelope")
	}
	if !sawResult || !resultEnv.TimedOut {
		t.Errorf("want a terminal tool_result marked timed out; got %+v", resultEnv)
	}
	if !strings.Contains(resultEnv.Result, "(timed out after 1s)") {
		t.Errorf("tool_result result = %q, want a (timed out after 1s) marker", resultEnv.Result)
	}
	if resultEnv.FinishedAt < resultEnv.StartedAt || resultEnv.StartedAt <= 0 {
		t.Errorf("timed-out envelope clocks = start %d finish %d, want start>0 and finish>=start", resultEnv.StartedAt, resultEnv.FinishedAt)
	}

	// The committed history holds the timed-out result, marked timed out (not
	// cancelled), with the marker in its content so the model sees it.
	var committed *llm.ChatMessage
	for i := range res.History {
		if res.History[i].Role == "tool" && res.History[i].ToolCallID == "call_1" {
			committed = &res.History[i]
		}
	}
	if committed == nil {
		t.Fatal("missing committed tool message for call_1")
	}
	if !committed.TimedOut || committed.Cancelled {
		t.Errorf("committed message flags = timed_out %v cancelled %v, want timed_out only", committed.TimedOut, committed.Cancelled)
	}
	if !strings.Contains(committed.Content, "(timed out after 1s)") {
		t.Errorf("committed content = %q, want the timeout marker", committed.Content)
	}
}

// readImageProvider answers the provider's private file read
// (tools.AssetReadTool) with one payload, the way a real execution provider
// does: the resolved path, the size, and the bytes base64-encoded.
type readImageProvider struct {
	path string
	data []byte
}

func (readImageProvider) Defs() []llm.Tool    { return tools.Defs() }
func (readImageProvider) Environment() string { return "" }

func (p readImageProvider) Run(_ context.Context, name string, _ []byte) (io.ReadCloser, error) {
	if name != tools.AssetReadTool {
		return nil, fmt.Errorf("unexpected tool %q", name)
	}
	payload, err := json.Marshal(map[string]any{
		"path": p.path,
		"size": len(p.data),
		"data": base64.StdEncoding.EncodeToString(p.data),
	})
	if err != nil {
		return nil, err
	}
	return &chunkStream{chunks: []string{string(payload)}}, nil
}

// pngBytes is a minimal PNG: the signature alone is enough for the bytes to be
// recognized as a picture.
func pngBytes() []byte { return []byte("\x89PNG\r\n\x1a\nand pixels") }

// readImageServer serves a model that calls read_image once and then replies
// plainly, so a test can drive the whole read_image path.
func readImageServer(t *testing.T) *httptest.Server {
	t.Helper()
	var calls int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls++
		w.Header().Set("Content-Type", "text/event-stream")
		if calls == 1 {
			fmt.Fprint(w,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read_image","arguments":"{\"path\":\"shot.png\",\"porter_action_description\":\"look at the screenshot\",\"porter_timeout_seconds\":30}"}}]},"finish_reason":"tool_calls"}]}`+"\n\n"+
					`data: [DONE]`+"\n")
			return
		}
		fmt.Fprint(w,
			`data: {"choices":[{"delta":{"content":"a cat"},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":3}}`+"\n\n"+
				`data: [DONE]`+"\n")
	}))
	t.Cleanup(srv.Close)
	return srv
}

// TestRunTurnReadImagePublishesAndCarriesPicture covers the whole read_image
// path: the model asks for a picture, the provider reads it, the agent publishes
// it as an asset, and the tool result names that asset and carries the picture
// for the model view — while the committed history stays text only.
func TestRunTurnReadImagePublishesAndCarriesPicture(t *testing.T) {
	srv := readImageServer(t)
	client := llm.NewClient(config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}, nil)

	var publishedName string
	hooks := RunHooks{PublishAsset: func(name string, data []byte) (string, error) {
		publishedName = name
		return "/assets/sessions/s/abc/" + name, nil
	}}
	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("look at shot.png")},
		readImageProvider{path: "/tmp/shot.png", data: pngBytes()}, nil, nil, hooks)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	if publishedName != "shot.png" {
		t.Errorf("published %q, want shot.png", publishedName)
	}
	var toolMsg *llm.ChatMessage
	for i := range res.History {
		if res.History[i].Role == "tool" {
			toolMsg = &res.History[i]
		}
	}
	if toolMsg == nil {
		t.Fatal("no tool result was committed")
	}
	if toolMsg.ToolOutput == nil || len(toolMsg.ToolOutput.Images) != 1 {
		t.Fatalf("tool result carries no picture: %+v", toolMsg.ToolOutput)
	}
	if got := toolMsg.ToolOutput.Images[0].URL; got != "/assets/sessions/s/abc/shot.png" {
		t.Errorf("image URL = %q, want the published asset URL", got)
	}
	if !strings.Contains(toolMsg.Content, "saved as /assets/sessions/s/abc/shot.png") {
		t.Errorf("result text = %q, want it to name the asset URL", toolMsg.Content)
	}
	// The committed history keeps the result as text; the picture rides on the
	// metadata and the model view attaches it, so no note is stored.
	for _, m := range res.History {
		if m.Role == "user" && strings.HasPrefix(m.Content, "[read_image:") {
			t.Errorf("the model-view note leaked into committed history: %+v", m)
		}
	}
}

// bigNoisyPNG encodes a w×h picture of random colours: it compresses about as
// badly as a screenshot, so a big one is reliably over the model's image cap.
func bigNoisyPNG(t *testing.T, w, h int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	rnd := rand.New(rand.NewSource(1))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.Set(x, y, color.RGBA{R: uint8(rnd.Intn(256)), G: uint8(rnd.Intn(256)), B: uint8(rnd.Intn(256)), A: 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("encode png: %v", err)
	}
	return buf.Bytes()
}

// TestRunTurnReadImageShrinksABigPicture checks that a picture the model reads
// is fitted to the size the providers accept before it is stored, because the
// model view re-sends it on every later request.
func TestRunTurnReadImageShrinksABigPicture(t *testing.T) {
	srv := readImageServer(t)
	client := llm.NewClient(config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}, nil)

	big := bigNoisyPNG(t, 1600, 1600)
	if int64(len(big)) <= asset.ImageMaxBytes {
		t.Fatalf("test picture is %s, want it over the %s cap", asset.HumanBytes(int64(len(big))), asset.HumanBytes(asset.ImageMaxBytes))
	}
	var published []byte
	hooks := RunHooks{PublishAsset: func(name string, data []byte) (string, error) {
		published = data
		return "/assets/sessions/s/abc/" + name, nil
	}}
	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("look at shot.png")},
		readImageProvider{path: "/tmp/shot.png", data: big}, nil, nil, hooks)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	if published == nil {
		t.Fatal("the picture was never published")
	}
	if int64(len(published)) > asset.ImageMaxBytes {
		t.Errorf("published %s, want at most %s", asset.HumanBytes(int64(len(published))), asset.HumanBytes(asset.ImageMaxBytes))
	}
	var toolMsg *llm.ChatMessage
	for i := range res.History {
		if res.History[i].Role == "tool" {
			toolMsg = &res.History[i]
		}
	}
	if toolMsg == nil {
		t.Fatal("no tool result was committed")
	}
	if !strings.Contains(toolMsg.Content, "shrunk from") {
		t.Errorf("result text = %q, want it to say the picture was shrunk", toolMsg.Content)
	}
}

// TestRunTurnReadImageRefusesAnAnimatedOverCap checks that a GIF over the cap
// is reported to the model instead of being flattened to one frame and sent.
func TestRunTurnReadImageRefusesAnAnimatedOverCap(t *testing.T) {
	srv := readImageServer(t)
	client := llm.NewClient(config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}, nil)

	var gifBuf bytes.Buffer
	if err := gifenc.Encode(&gifBuf, image.NewPaletted(image.Rect(0, 0, 4, 4), color.Palette{color.Black}), nil); err != nil {
		t.Fatalf("encode gif: %v", err)
	}
	big := append(gifBuf.Bytes(), make([]byte, asset.ImageMaxBytes+1)...)
	published := false
	hooks := RunHooks{PublishAsset: func(name string, data []byte) (string, error) {
		published = true
		return "/assets/sessions/s/abc/" + name, nil
	}}
	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("look at shot.gif")},
		readImageProvider{path: "/tmp/shot.gif", data: big}, nil, nil, hooks)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	if published {
		t.Error("an animated picture over the cap was published")
	}
	var toolMsg *llm.ChatMessage
	for i := range res.History {
		if res.History[i].Role == "tool" {
			toolMsg = &res.History[i]
		}
	}
	if toolMsg == nil {
		t.Fatal("no tool result was committed")
	}
	if !strings.Contains(toolMsg.Content, "cannot be shrunk") || !strings.Contains(toolMsg.Content, "PNG or JPEG") {
		t.Errorf("result text = %q, want a refusal that says what to do", toolMsg.Content)
	}
}

// TestRunTurnReadImageRejectsNonPicture checks that bytes that are not a picture
// type the providers accept are reported as a tool error, and never published.
func TestRunTurnReadImageRejectsNonPicture(t *testing.T) {
	srv := readImageServer(t)
	client := llm.NewClient(config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}, nil)

	published := false
	hooks := RunHooks{PublishAsset: func(name string, data []byte) (string, error) {
		published = true
		return "/assets/sessions/s/abc/" + name, nil
	}}
	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("look at shot.png")},
		readImageProvider{path: "/tmp/notes.txt", data: []byte("this is not a picture")}, nil, nil, hooks)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	if published {
		t.Error("a non-picture file was published as an asset")
	}
	var toolMsg *llm.ChatMessage
	for i := range res.History {
		if res.History[i].Role == "tool" {
			toolMsg = &res.History[i]
		}
	}
	if toolMsg == nil {
		t.Fatal("no tool result was committed")
	}
	if !strings.Contains(toolMsg.Content, "is not a png, jpeg, gif, or webp picture") {
		t.Errorf("result = %q, want a clear refusal naming the accepted types", toolMsg.Content)
	}
	if toolMsg.ToolOutput != nil && len(toolMsg.ToolOutput.Images) > 0 {
		t.Errorf("a refused read still carried a picture: %+v", toolMsg.ToolOutput)
	}
}

// generateImageServer serves a model that calls generate_image once and then
// replies, so a test can drive the tool end to end.
func generateImageServer(t *testing.T) *httptest.Server {
	t.Helper()
	var calls int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls++
		w.Header().Set("Content-Type", "text/event-stream")
		if calls == 1 {
			fmt.Fprint(w,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"generate_image","arguments":"{\"prompt\":\"a red apple on a wooden table\",\"porter_action_description\":\"draw the apple\",\"porter_timeout_seconds\":300}"}}]},"finish_reason":"tool_calls"}]}`+"\n\n"+
					`data: [DONE]`+"\n")
			return
		}
		fmt.Fprint(w,
			`data: {"choices":[{"delta":{"content":"here it is"},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":3}}`+"\n\n"+
				`data: [DONE]`+"\n")
	}))
	t.Cleanup(srv.Close)
	return srv
}

// TestRunTurnGenerateImageReturnsAssetURL covers the generate_image path: the
// model asks for a picture, the caller's hook makes and stores it, and the
// result names the asset URL so the model can show it or use it again.
//
// The picture is deliberately not attached to the model's context: a
// generation returns a URL and nothing else, so repeating it costs no tokens.
func TestRunTurnGenerateImageReturnsAssetURL(t *testing.T) {
	srv := generateImageServer(t)
	client := llm.NewClient(config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}, nil)

	var gotPrompt string
	hooks := RunHooks{GenerateImage: func(_ context.Context, prompt string, images []string) (string, error) {
		gotPrompt = prompt
		if len(images) != 0 {
			t.Errorf("images = %v, want none for a plain prompt", images)
		}
		return "/assets/sessions/s/abc/generated.png", nil
	}}
	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("draw an apple")},
		tools.NewDispatcher(), nil, nil, hooks)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	if gotPrompt != "a red apple on a wooden table" {
		t.Errorf("prompt = %q, want the model's prompt", gotPrompt)
	}
	var toolMsg *llm.ChatMessage
	for i := range res.History {
		if res.History[i].Role == "tool" {
			toolMsg = &res.History[i]
		}
	}
	if toolMsg == nil {
		t.Fatal("no tool result was committed")
	}
	if !strings.Contains(toolMsg.Content, "/assets/sessions/s/abc/generated.png") {
		t.Errorf("result = %q, want it to name the asset URL", toolMsg.Content)
	}
	if toolMsg.ToolOutput != nil && len(toolMsg.ToolOutput.Images) > 0 {
		t.Errorf("a generation attached a picture to the context; it should return a URL only: %+v", toolMsg.ToolOutput)
	}
}

// TestRunTurnGenerateImageWithNoModel checks that a server with no image model
// says so in the tool result instead of failing the turn.
func TestRunTurnGenerateImageWithNoModel(t *testing.T) {
	srv := generateImageServer(t)
	client := llm.NewClient(config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}, nil)

	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("draw an apple")},
		tools.NewDispatcher(), nil, nil, RunHooks{})
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	var toolMsg *llm.ChatMessage
	for i := range res.History {
		if res.History[i].Role == "tool" {
			toolMsg = &res.History[i]
		}
	}
	if toolMsg == nil {
		t.Fatal("no tool result was committed")
	}
	if !strings.Contains(toolMsg.Content, "no image model is configured") {
		t.Errorf("result = %q, want a clear message about the missing image model", toolMsg.Content)
	}
}

// TestRunTurnRepairsUnpairedHistory covers the history a stop or a restart
// leaves behind: an assistant message that asks for two tool calls with a
// result for only one. Providers reject that shape, so the request the agent
// sends must answer both calls.
func TestRunTurnRepairsUnpairedHistory(t *testing.T) {
	var mu sync.Mutex
	var sent []json.RawMessage
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []json.RawMessage `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode request: %v", err)
		}
		mu.Lock()
		sent = req.Messages
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w, `data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}`+"\n\n"+"data: [DONE]\n")
	}))
	defer srv.Close()

	client := llm.NewClient(config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}, nil)
	history := []llm.ChatMessage{
		llm.UserMessage("run both"),
		llm.AssistantMessage("", "", []llm.ToolCall{
			{ID: "call_1", Type: "function", Function: llm.ToolFunction{Name: "shell", Arguments: `{"command":"echo one"}`}},
			{ID: "call_2", Type: "function", Function: llm.ToolFunction{Name: "shell", Arguments: `{"command":"echo two"}`}},
		}),
		llm.ToolResult("call_1", "one"),
	}
	if _, err := RunTurn(context.Background(), client, history, tools.NewDispatcher(), nil, nil); err != nil {
		t.Fatalf("RunTurn: %v", err)
	}

	mu.Lock()
	defer mu.Unlock()
	results := map[string]string{}
	for _, raw := range sent {
		var msg struct {
			Role       string `json:"role"`
			ToolCallID string `json:"tool_call_id"`
			Content    string `json:"content"`
		}
		if err := json.Unmarshal(raw, &msg); err != nil {
			t.Fatalf("unmarshal message: %v", err)
		}
		if msg.Role == "tool" {
			results[msg.ToolCallID] = msg.Content
		}
	}
	if results["call_1"] != "one" {
		t.Errorf("call_1 result = %q, want the recorded result", results["call_1"])
	}
	if results["call_2"] != llm.InterruptedToolResult {
		t.Errorf("call_2 result = %q, want the interrupted marker", results["call_2"])
	}
}

// TestRunTurnLabelsEmptyToolResult verifies a tool that exits without any
// output commits a marker, not an empty string. A blank result leaves the model
// unable to tell "produced nothing" from "output lost".
func TestRunTurnLabelsEmptyToolResult(t *testing.T) {
	srv, _ := toolServer(t)
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)

	var got []api.Envelope
	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("run it")},
		&fakeToolProvider{}, func(env api.Envelope) { got = append(got, env) }, nil)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}

	var committed string
	for _, m := range res.History {
		if m.Role == "tool" && m.ToolCallID == "call_1" {
			committed = m.Content
		}
	}
	if committed != NoOutputMarker {
		t.Errorf("committed empty result = %q, want %q", committed, NoOutputMarker)
	}
	var terminal string
	for _, env := range got {
		if env.Kind == api.KindToolResult {
			terminal = env.Result
		}
	}
	if terminal != NoOutputMarker {
		t.Errorf("terminal envelope result = %q, want %q", terminal, NoOutputMarker)
	}
}

// quietSpoolProvider streams the given chunks for every tool except the private
// spool write. That write answers with an empty stream, or fails with spoolErr
// when it is set, standing in for a provider whose confirmation never arrives.
type quietSpoolProvider struct {
	chunks   []string
	spoolErr error
}

func (p *quietSpoolProvider) Defs() []llm.Tool    { return tools.Defs() }
func (p *quietSpoolProvider) Environment() string { return "" }

func (p *quietSpoolProvider) Run(ctx context.Context, name string, args []byte) (io.ReadCloser, error) {
	if name == tools.SpoolWriteTool {
		if p.spoolErr != nil {
			return &failingStream{err: p.spoolErr}, nil
		}
		return &chunkStream{}, nil
	}
	return &chunkStream{chunks: p.chunks}, nil
}

// failingStream fails every read, standing in for a result stream the provider
// closed with an error instead of a result.
type failingStream struct{ err error }

func (s *failingStream) Read([]byte) (int, error) { return 0, s.err }
func (s *failingStream) Close() error             { return nil }

// spoolTurnResult runs a turn in which the model spools a shell result, and
// returns the committed spool_output result the model would read next.
func spoolTurnResult(t *testing.T, provider tools.Provider) string {
	t.Helper()
	turns := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		turns++
		switch turns {
		case 1:
			fmt.Fprintf(w,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"shell","arguments":"{\"command\":\"echo hi\",\"porter_action_description\":\"produce the bytes to spool\",\"porter_timeout_seconds\":30}"}}]},"finish_reason":"tool_calls"}]}`+"\n\n"+
					`data: [DONE]`+"\n")
		case 2:
			fmt.Fprintf(w,
				`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_2","type":"function","function":{"name":"spool_output","arguments":"{\"call_id\":\"call_1\",\"porter_action_description\":\"save the bytes to a file\",\"porter_timeout_seconds\":30}"}}]},"finish_reason":"tool_calls"}]}`+"\n\n"+
					`data: [DONE]`+"\n")
		default:
			fmt.Fprint(w,
				`data: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}`+"\n\n"+
					`data: [DONE]`+"\n")
		}
	}))
	defer srv.Close()

	cfg := config.Config{BaseURL: srv.URL + "/v1", Model: "test", APIKey: "k"}
	client := llm.NewClient(cfg, nil)

	res, err := RunTurn(context.Background(), client, []llm.ChatMessage{llm.UserMessage("save it")},
		provider, nil, nil)
	if err != nil {
		t.Fatalf("RunTurn: %v", err)
	}
	for _, m := range res.History {
		if m.Role == "tool" && m.ToolCallID == "call_2" {
			return m.Content
		}
	}
	t.Fatal("no spool_output result in history")
	return ""
}

// TestRunTurnSpoolEmptyConfirmationIsAnError checks that a provider streaming
// nothing fails the call. An empty confirmation means the write never
// happened, so reporting it as a success would send the model to a missing file.
func TestRunTurnSpoolEmptyConfirmationIsAnError(t *testing.T) {
	committed := spoolTurnResult(t, &quietSpoolProvider{chunks: []string{"the result bytes"}})
	if !strings.HasPrefix(committed, "error: spool_output:") {
		t.Errorf("spool_output result = %q, want an error", committed)
	}
	if !strings.Contains(committed, ".porter/out/call_1") {
		t.Errorf("spool_output result = %q, want it to name the destination", committed)
	}
}

// TestRunTurnSpoolReportsABrokenStream checks that the write's stream error
// reaches the model: a dropped exec connection reported as a success is how a
// spooled file came to be missing while the model believed it was there.
func TestRunTurnSpoolReportsABrokenStream(t *testing.T) {
	lost := errors.New("execution host disconnected")
	committed := spoolTurnResult(t, &quietSpoolProvider{chunks: []string{"the result bytes"}, spoolErr: lost})
	if !strings.Contains(committed, lost.Error()) {
		t.Errorf("spool_output result = %q, want it to carry %q", committed, lost)
	}
}

// TestResultMetaMarksBuiltinSkillWhole checks the one result the model view must
// not cut: a skill body compiled into the binary. A filesystem skill and any
// other tool keep the head-and-tail budget.
func TestResultMetaMarksBuiltinSkillWhole(t *testing.T) {
	big := strings.Repeat("x", 40000)
	m := resultMeta(tools.LoadSkillTool, `{"name":"`+humanize.SkillName+`"}`, big)
	if !m.Whole || m.Truncated || m.ShownBytes != m.TotalBytes || m.TotalBytes != len(big) {
		t.Errorf("built-in skill load not marked whole: %+v", m)
	}
	if m := resultMeta(tools.LoadSkillTool, `{"name":"a-filesystem-skill"}`, big); m.Whole || !m.Truncated {
		t.Errorf("filesystem skill load marked whole: %+v", m)
	}
	if m := resultMeta("shell", `{}`, big); m.Whole || !m.Truncated {
		t.Errorf("shell result marked whole: %+v", m)
	}
}
