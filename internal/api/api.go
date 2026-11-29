// Package api defines how a thin porter client talks to the server that owns
// conversation state. The server is the source of truth: clients are stateless,
// rendering from a history poll and a live event bus, and the only thing they
// send is a command (create a session, append a user message).
package api

import (
	"porter/internal/codec"
	"porter/internal/llm"
)

// Routes the client can reach. All are served by the server; {id} is a session
// id substituted at request time.
const (
	// SessionsPath is the session collection: POST creates a session,
	// GET lists them (newest first).
	SessionsPath = "/api/sessions"
	// SessionsStreamPath streams a ping whenever the session list's visible
	// state changes — a turn starts or ends, or a chat is created, archived,
	// unarchived, or renamed — so the web sidebar can refresh live instead of
	// polling: GET (Server-Sent Events; the payload is a "sessions" event with
	// no data, and the client re-reads SessionsPath on each one).
	SessionsStreamPath = "/api/sessions/stream"
	// SessionHistoryPath returns a session's authoritative history and seq: GET.
	SessionHistoryPath = "/api/sessions/{id}"
	// SessionViewPath renders a session's committed history as an HTML
	// fragment for the chat page. GET.
	SessionViewPath = "/api/sessions/{id}/view"
	// SessionMessagesPath appends a user message and queues a turn: POST.
	SessionMessagesPath = "/api/sessions/{id}/messages"
	// SessionEventsPath subscribes to a session's event bus: GET (NDJSON).
	SessionEventsPath = "/api/sessions/{id}/events"
	// SessionStreamPath streams a session's event bus as Server-Sent Events.
	SessionStreamPath = "/api/sessions/{id}/stream"
	// SessionRunsPath lists a session's in-flight tool runs (those started but
	// not yet finished), so a client that connects or reconnects mid-run can
	// reconstruct running blocks from the server's authoritative state: GET.
	SessionRunsPath = "/api/sessions/{id}/runs"
	// SessionLivePath returns a session's in-flight LLM stream tail — every
	// live LLM envelope since the last commit, plus the newest live position —
	// so a client whose /view render wiped a live bubble (or that otherwise
	// missed the stream) can re-seed it instead of waiting for the turn's next
	// commit: GET.
	SessionLivePath = "/api/sessions/{id}/live"
	// SessionExecPath registers a client as the session's execution provider
	// and holds the connection open for exec requests: GET (NDJSON requests).
	SessionExecPath = "/api/sessions/{id}/exec"
	// SessionExecResultPath streams a tool call's output back to the server,
	// after the client runs it: POST (streaming body).
	SessionExecResultPath = "/api/sessions/{id}/exec/{call_id}"
	// SessionCancelPath cancels an in-flight tool run, stopping the running
	// command and ending the turn: POST.
	SessionCancelPath = "/api/sessions/{id}/cancel/{call_id}"
	// SessionStopPath aborts the session's currently running turn: the model
	// stream is cancelled (committing any partial reply, marked interrupted),
	// any running tool is stopped, and the turn ends with a stopped marker.
	// POST.
	SessionStopPath = "/api/sessions/{id}/stop"
	// SessionArchivePath marks a session archived, folding it out of the
	// active sidebar list and into the Archived folder: POST. Idempotent.
	SessionArchivePath = "/api/sessions/{id}/archive"
	// SessionUnarchivePath restores an archived session to the active list:
	// POST. Idempotent. Sending any message to an archived session also
	// unarchives it server-side, so this endpoint is the explicit button.
	SessionUnarchivePath = "/api/sessions/{id}/unarchive"
	// SessionRenamePath sets (or clears) a session's custom display name:
	// POST. Names are display-only; an empty (or whitespace-only) name clears
	// back to the first-message preview. Renaming an archived session keeps it
	// archived.
	SessionRenamePath = "/api/sessions/{id}/rename"
	// SessionHumanizePath runs a plain-language humanize pass on a committed
	// assistant message, adding another variant tab: POST. The pass chains
	// from the message's latest variant (or the original message when none
	// exist) and runs in the background; the response is accepted before the
	// pass finishes, and the UI tracks it via variant_started / variant_ready
	// envelopes on the bus.
	SessionHumanizePath = "/api/sessions/{id}/messages/{seq}/humanize"
	// SessionExecContextPath registers the environment context of the connected
	// execution provider (system, working directory, files, skills): POST.
	SessionExecContextPath = "/api/sessions/{id}/exec/context"
	// SessionExecStatusPath returns the session's current execution provider
	// status (connected/local + its reported context): GET.
	SessionExecStatusPath = "/api/sessions/{id}/exec/status"
	// SessionExecSelectPath switches the session's active execution provider
	// to the client named in the body ("local" for the server process): POST.
	SessionExecSelectPath = "/api/sessions/{id}/exec/select"
	// SessionSandboxPath rebuilds a session's execution environment: it
	// releases whatever environment the chat has now (the server-local folder
	// and any host sandbox) and builds a fresh one on the host named in the
	// body ("" or "local" for a fresh server-local folder). Use it to move a
	// chat to a different host, or to rebuild a sandbox the chat lost when it
	// was archived. An archived chat is unarchived first. POST.
	SessionSandboxPath = "/api/sessions/{id}/sandbox"

	// HostsPath lists the registered execution hosts — persistent agents (e.g.
	// on a laptop) that can provision execution contexts for new sessions: GET.
	HostsPath = "/api/hosts"
	// HostExecPath is a host's persistent connection: the server pushes
	// provision requests down it as NDJSON. The host's id is its path segment,
	// like a session's exec connection: GET.
	HostExecPath = "/api/hosts/{host_id}/exec"
	// HostContextPath registers a host's base environment context (system,
	// default working directory, files, skills): POST.
	HostContextPath = "/api/hosts/{host_id}/context"
	// HostProviderErrorPath reports that a host failed to provision a provider
	// (e.g. a requested repo could not be checked out): POST.
	HostProviderErrorPath = "/api/hosts/{host_id}/providers/{provider_id}/error"
	// SandboxOfferPath answers an execution host's startup offer of the
	// sandbox folders it found on disk: the server says which still belong to
	// live chats (keep) and which are dead (refuse). POST.
	SandboxOfferPath = "/api/hosts/{host_id}/sandboxes/offer"
)

// RepoRef names one local git repository to sandbox a session in, and the
// base branch ("" = the repo's HEAD) to check out. A sandboxed provision
// carries one RepoRef per repo: the host creates a git worktree for each — a
// fresh branch porter/<provider_id> (the second worktree of the same repo gets
// porter/<provider_id>-2, and so on) — inside a container directory that
// becomes the session's working directory, so a chat can work across several
// repos at once without trampling anyone. Repeating the same repo with
// different branches compares branches side by side.
type RepoRef struct {
	Path   string `json:"path"`
	Branch string `json:"branch,omitempty"`
}

// HostRequest is one message the server pushes to a registered execution host
// over its persistent exec connection. Kind "provision" asks the host to
// create an execution environment (a sandbox) for a session and register
// itself as that session's execution provider — the roadmap's Execution Host:
// provisioning creates an environment and returns an Execution Provider. Kind
// "release" asks the host to tear down a sandbox it created earlier (sent
// when the session that owns it is archived). Every provision is sandboxed:
// the host creates a fresh container directory under its sandbox root and
// serves it as the session's working directory. Repos names the local git
// repositories to check out into the sandbox (a git worktree each); with no
// Repos the sandbox is empty.
type HostRequest struct {
	Kind string `json:"kind"` // "provision" | "release"
	// ProviderID is the id the host's provisioned provider registers under on
	// the session. The server generates it so it is unique and safe.
	ProviderID string `json:"provider_id,omitempty"`
	// SessionID is the session the provider will serve.
	SessionID string    `json:"session_id,omitempty"`
	Repos     []RepoRef `json:"repos,omitempty"`
}

// SandboxOfferRequest is the body of an execution host's startup offer: the
// provider ids of the sandbox folders it found on disk (each folder is named
// by the provider id that served it). The host offers the folders on disk
// minus the ones it is already serving.
type SandboxOfferRequest struct {
	Providers []string `json:"providers"`
}

// SandboxVerdict is the server's answer for one offered sandbox folder: keep
// it (it still belongs to a live chat; SessionID names the chat to reconnect
// it to) or refuse it (archived or unknown — the host cleans it up).
type SandboxVerdict struct {
	ProviderID string `json:"provider_id"`
	Keep       bool   `json:"keep"`
	SessionID  string `json:"session_id,omitempty"`
}

// SandboxOfferResponse is the server's full answer to a host's offer: one
// verdict per offered folder, in the same order.
type SandboxOfferResponse struct {
	Verdicts []SandboxVerdict `json:"verdicts"`
}

// MaxStreamLineBytes is the ceiling for one NDJSON line on the streams a client
// reads from the server: exec requests, host requests, and event envelopes.
// bufio.Scanner's default is 64 KiB, which tool arguments and tool results blow
// past — a tool result rides a single escaped string, and a 49 KB result became
// a 72 KB exec request. A larger line fails the scan, which kills the
// connection, so the limit must sit above any payload the tools carry. The
// scanner grows its buffer only when a long line arrives, so the ceiling costs
// nothing until it is used, and it still bounds a corrupt or hostile stream.
const MaxStreamLineBytes = 16 << 20 // 16 MiB

// ExecRequest is one message the server pushes to a session's execution
// provider over its exec subscription. A normal request carries a tool call to
// run (CallID/Name/Arguments); a cancellation request carries only Cancel=true
// and tells the client to stop its currently running command (the agent runs
// tools one at a time, so there is at most one).
type ExecRequest struct {
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
	Cancel    bool   `json:"cancel,omitempty"`
}

// SessionInfo is returned by POST /api/sessions. It carries the new session's
// id, its (empty) history, and the seq to resume the bus from.
type SessionInfo struct {
	ID      string            `json:"id"`
	History []llm.ChatMessage `json:"history"`
	Seq     uint64            `json:"seq"`
	// Warning, when set, reports a non-fatal problem from session creation —
	// today: a requested execution host could not be provisioned, so the
	// session falls back to local execution until the host connects.
	Warning string `json:"warning,omitempty"`
}

// CreateRequest is the optional body of POST /api/sessions. Host names an
// execution host to provision the new session's execution provider on ("" or
// "local" uses the server process); Repos is passed to the host so it can
// check out those repos into the session's sandbox (one git worktree per
// repo). Hosts always sandbox: a session with no Repos gets an empty sandbox.
type CreateRequest struct {
	Host  string    `json:"host,omitempty"`
	Repos []RepoRef `json:"repos,omitempty"`
}

// ReprovisionRequest is the body of POST /api/sessions/{id}/sandbox: rebuild
// the session's execution environment. Host names the execution host to build
// the fresh sandbox on ("" or "local" rebuilds the server-local folder);
// Repos lists the git repos to check out into a host sandbox (one worktree
// per repo), the same as a create request. The request shape mirrors
// CreateRequest, so the web UI posts the same form fields.
type ReprovisionRequest struct {
	Host  string    `json:"host,omitempty"`
	Repos []RepoRef `json:"repos,omitempty"`
}

// ReprovisionResponse reports the outcome of POST /api/sessions/{id}/sandbox.
// Host is the host the fresh sandbox was built on ("" or "local" for the
// server-local folder). A build failure is returned as an error status, not a
// warning: the caller asked for this environment on purpose.
type ReprovisionResponse struct {
	Host string `json:"host,omitempty"`
}

// HostSummary describes one registered execution host for the web UI's "new
// chat on" picker: a persistent agent (e.g. on a laptop) that can provision
// execution contexts.
type HostSummary struct {
	ID        string       `json:"id"`
	Name      string       `json:"name,omitempty"`
	Kind      string       `json:"kind"` // "host"
	Connected bool         `json:"connected"`
	Context   *ExecContext `json:"context,omitempty"`
}

// HostsResponse is returned by GET /api/hosts.
type HostsResponse struct {
	Hosts []HostSummary `json:"hosts"`
}

// ProviderErrorRequest is the body of POST .../providers/{provider_id}/error.
type ProviderErrorRequest struct {
	Error string `json:"error"`
}

// AppendRequest is the body of POST /api/sessions/{id}/messages. Images are
// pictures attached to the message; they travel inline as data URLs, so no
// separate upload step is needed.
type AppendRequest struct {
	Content string          `json:"content"`
	Images  []llm.ImagePart `json:"images,omitempty"`
}

// RenameRequest is the body of POST /api/sessions/{id}/rename. Name is the
// session's new custom display name; empty (or whitespace-only) clears it
// back to the first-message preview.
type RenameRequest struct {
	Name string `json:"name"`
}

// SessionHistory is the authoritative conversation state returned by
// GET /api/sessions/{id}. History is exactly the committed messages with
// seq <= Seq; a client that replays the bus with `since=seq` gets the rest with
// no gap and no overlap.
type SessionHistory struct {
	History []llm.ChatMessage `json:"history"`
	Seq     uint64            `json:"seq"`
}

// RunInfo describes one in-flight tool run. Output is the partial result
// accumulated so far (the server is the source of truth for what has been
// produced while the client was disconnected). StartedAt is the server clock.
type RunInfo struct {
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
	StartedAt int64  `json:"started_at"`
	Output    string `json:"output"`
}

// RunsResponse is returned by GET /api/sessions/{id}/runs. Now is the server's
// clock at response time, so a client can compute a server-accurate elapsed
// time for each run regardless of clock skew.
type RunsResponse struct {
	Now  int64     `json:"now"`
	Runs []RunInfo `json:"runs"`
}

// LiveResponse is returned by GET /api/sessions/{id}/live. Events is the
// session's in-flight LLM stream tail (every live LLM envelope since the last
// commit, in order); Seq is the live position of the newest one. A client that
// re-seeds its streaming view applies Events, skips live envelopes it already
// applied (live_seq <= Seq), and continues from there.
type LiveResponse struct {
	Seq    uint64     `json:"seq"`
	Events []Envelope `json:"events"`
}

// Envelope kinds carried on a session's event bus. An Envelope is the union of
// everything a subscriber can receive: a live LLM Event, a system-side fact
// (tool results, and later subagent or execution notices), or a session
// lifecycle marker.
const (
	// KindLLM wraps a codec.Event from the running turn, for real-time rendering.
	KindLLM = "llm"
	// KindToolResult reports that the agent ran a tool and got this result. It
	// comes from our system, not the model.
	KindToolResult = "tool_result"
	// KindToolResultDelta reports one live chunk of a running tool's output,
	// streamed as the tool produces it. It comes from our system, not the
	// model. The terminal KindToolResult (full result) still follows once the
	// tool exits, so subscribers reconcile to one complete record and the REPL
	// keeps a single audit line.
	KindToolResultDelta = "tool_result_delta"
	// KindToolStarted marks that a tool run began, carrying the server's start
	// clock and the call's arguments. It is emitted once the tool starts (not
	// when it first produces output), so clients can show an honest
	// queued -> running transition with an elapsed timer even for silent
	// tools. The terminal KindToolResult then carries start/finish clocks so
	// the final duration is server-derived.
	KindToolStarted = "tool_started"
	// KindToolCancelled reports that a running tool was aborted (e.g. the user
	// clicked Cancel in the UI). It carries the partial output accumulated so
	// far plus the server start/finish clocks, and is terminal like
	// KindToolResult: the run leaves the in-flight set and the turn ends. The
	// committed role-"tool" message still follows, marked cancelled, so history
	// is transparent. A tool that exceeds its porter_timeout_seconds deadline
	// is NOT a cancel: it is reported as a plain KindToolResult with the
	// TimedOut flag, and the turn continues.
	KindToolCancelled = "tool_cancelled"
	// KindMessage marks a message the server just committed to history, stamped
	// with its seq. This is what reconciles a subscriber with history.
	KindMessage = "message_committed"
	// KindTurnDone marks that a turn finished, carrying its usage split into
	// cached/uncached input and output tokens.
	KindTurnDone = "turn_completed"
	// KindResync tells a subscriber its `since` is too old to bridge to live;
	// it must refetch history and resubscribe. No further lines follow.
	KindResync = "resync"
	// KindExecStatus broadcasts the session's current execution provider
	// status (connected/local + its reported context) whenever it changes. It
	// comes from our system, not the model.
	KindExecStatus = "exec_status"
	// KindSessionRenamed broadcasts that the session's custom display name
	// changed (set or cleared). It is live-only, like KindExecStatus — never
	// replayed, because a freshly loaded page gets the name from GET
	// /api/sessions.
	KindSessionRenamed = "session_renamed"
	// KindVariantStarted announces that a humanize pass on a committed
	// assistant message has begun, so the UI can show a pending tab. The pass
	// itself is derived data: it is not a message, never enters history or the
	// model's context, and is not persisted until it completes.
	KindVariantStarted = "variant_started"
	// KindVariant carries the terminal state of a humanize pass: its rewritten
	// content (variant_ready), or the error when the pass failed. The terminal
	// variant is also persisted, so a reload renders the same tabs the live
	// stream produced.
	KindVariant = "variant_ready"
)

// Envelope is a single NDJSON line on a session's event bus. Kind selects which
// fields are meaningful.
type Envelope struct {
	Kind string `json:"kind"`
	Seq  uint64 `json:"seq,omitempty"` // KindMessage, KindTurnDone
	// LiveSeq is the session's monotonic live-stream position, stamped on
	// every KindLLM envelope (and only those) as it is published. It is what
	// lets a client deduplicate the live tail when it is replayed — on an SSE
	// reconnect, or a /live re-seed after a /view swap: an envelope whose
	// LiveSeq is not newer than the last one the client applied is skipped, so
	// streamed text never double-appends. Unlike Seq (committed bus positions),
	// live positions are not persisted; they are rebuilt from zero at startup,
	// when no turns are in flight.
	LiveSeq uint64           `json:"live_seq,omitempty"` // KindLLM
	Event   *codec.Event     `json:"event,omitempty"`    // KindLLM
	Message *llm.ChatMessage `json:"message,omitempty"`  // KindMessage
	// MessageHTML is the server-rendered HTML for a committed assistant
	// message (KindMessage). It is set only for assistant messages with
	// content, so the SSE client can render the committed copy exactly as the
	// /view endpoint would (markdown) instead of approximating it client-side.
	// Plaintext messages (user, tool) are excluded; the client already renders
	// those identically to /view.
	MessageHTML string `json:"message_html,omitempty"` // KindMessage
	ToolCallID  string `json:"tool_call_id,omitempty"` // KindToolResult, KindToolResultDelta, KindToolStarted
	Name        string `json:"name,omitempty"`         // KindToolResult, KindToolResultDelta, KindToolStarted
	Arguments   string `json:"arguments,omitempty"`    // KindToolResult, KindToolStarted
	Result      string `json:"result,omitempty"`       // KindToolResult
	// TimedOut reports that a tool run was stopped because it exceeded the
	// porter_timeout_seconds deadline the model set on the call (see
	// llm.ChatMessage.TimedOut). Unlike a cancelled run, a timed-out run is a
	// normal result: the agent commits the partial output (with a "(timed out
	// after Ns)" marker) and continues the turn. Set on the terminal
	// KindToolResult envelope of a timed-out run, and carried on the committed
	// message (KindMessage) via the message's own json tag.
	TimedOut bool `json:"timed_out,omitempty"` // KindToolResult
	// ToolOutput is structured metadata about a tool result's size and model-view
	// presentation (total/shown bytes, truncation, recall). It is set on
	// KindToolResult (normal, cancelled, and recall_tool_output) and carried on the
	// KindMessage commit, so the live UI renders the same badge /view renders
	// from the persisted copy.
	ToolOutput *llm.ToolOutputMeta `json:"tool_output,omitempty"` // KindToolResult, KindMessage
	// Variant is one humanize pass on a committed assistant message: set on
	// KindVariantStarted (with no content yet) and KindVariant (with the
	// rewrite or the error).
	Variant *Variant `json:"variant,omitempty"` // KindVariantStarted, KindVariant
	Delta   string   `json:"delta,omitempty"`   // KindToolResultDelta
	// StartedAt/FinishedAt are the server-clock epoch-ms bounds of an element,
	// carried so the live UI can render local-time chips without ever sending
	// them to the model: a tool run's start/finish (KindToolStarted,
	// KindToolResult, KindToolCancelled) or a committed message's
	// send/generation bounds, copied from the message by commitEnv
	// (KindMessage — the clocks are json:"-" on ChatMessage, so the envelope
	// is how they reach live subscribers). Omitted when 0.
	StartedAt  int64  `json:"started_at,omitempty"`  // KindToolStarted, KindToolResult, KindToolCancelled, KindMessage
	FinishedAt int64  `json:"finished_at,omitempty"` // KindToolResult, KindToolCancelled, KindMessage
	TurnID     int64  `json:"turn_id,omitempty"`     // KindTurnDone
	TurnSeq    uint64 `json:"turn_seq,omitempty"`    // KindTurnDone (the user message seq that started the turn)
	// CachedInput/UncachedInput are the turn's prompt-token split (cache hits
	// vs misses); Output is its completion tokens. Total input is their sum,
	// derived where display needs it. KindTurnDone. On a KindMessage commit
	// Output is instead that one committed assistant message's own completion
	// tokens (copied from the message, which hides them json:"-"), so the live
	// client can show a per-reply tokens/second figure. Other kinds never set it.
	CachedInput   int `json:"cached_input,omitempty"`
	UncachedInput int `json:"uncached_input,omitempty"`
	Output        int `json:"output,omitempty"` // KindTurnDone, KindMessage (assistant)
	// GenerationMs is the turn's total model "busy" time in milliseconds — the
	// sum over its requests of FinishedAt-StartedAt on the assistant messages
	// they closed, excluding queue wait and tool execution. Paired with Output
	// it yields the turn's tokens/second. KindTurnDone.
	GenerationMs int64 `json:"generation_ms,omitempty"` // KindTurnDone
	// ContextTokens is the token count of the history at the end of the turn:
	// the prompt of the turn's last request plus that request's completion
	// tokens. It is not the turn's usage — each request re-sends the whole
	// conversation, so summing the turn's input would count the shared prefix
	// once per request. The last request's prompt already contains every prior
	// message and tool result, so this is the context size a following turn
	// starts from. KindTurnDone.
	ContextTokens int `json:"context_tokens,omitempty"`
	// TotalCachedInput/TotalUncachedInput/TotalOutput are the session's running
	// token totals — the sum over every completed turn, not just this one — so
	// a client can show a session total below the input box without re-deriving
	// it. The value is authoritative at the marker's bus position: events are
	// ordered, so a client that always sets its total from these fields
	// converges on the true session total even across replays (setting, never
	// adding, so the page-load baseline can't be double-counted). KindTurnDone.
	TotalCachedInput   int    `json:"total_cached_input,omitempty"`
	TotalUncachedInput int    `json:"total_uncached_input,omitempty"`
	TotalOutput        int    `json:"total_output,omitempty"` // KindTurnDone
	Error              string `json:"error,omitempty"`        // KindTurnDone
	// Stopped reports that the user aborted the turn (the Stop button) rather
	// than completing or failing. A stopped turn's partial reply (if any) is
	// already committed, marked interrupted. KindTurnDone.
	Stopped bool `json:"stopped,omitempty"`
	// Queue is the number of turns still waiting in the server's queue behind
	// the message this envelope commits. It is set on user KindMessage
	// envelopes (the server reports, at each turn start, how many messages are
	// queued after it) so the web client can show a live queue-depth indicator
	// without polling.
	// ExecStatus is the session's current execution provider status, published
	// whenever it changes (a client connected, disconnected, or swapped in).
	// KindExecStatus.
	ExecStatus *ExecStatus `json:"exec_status,omitempty"` // KindExecStatus
	// SessionName is the session's custom display name after a rename ("" when
	// cleared back to the preview fallback). KindSessionRenamed.
	SessionName string `json:"session_name,omitempty"` // KindSessionRenamed
	Queue       int    `json:"queue,omitempty"`        // KindMessage (user)
}

// Variant is one humanize pass on a committed assistant message, as broadcast
// on the bus. It is derived data: a rewritten copy shown as an extra tab in
// the web UI, never part of history or the model's context. KindVariantStarted
// announces a pass beginning (the UI shows a pending tab); KindVariant carries
// its result. Terminal variants are also persisted and rendered by /view, so a
// reload shows the same tabs the live stream produced.
type Variant struct {
	// MessageSeq is the bus seq of the assistant message being rewritten.
	MessageSeq uint64 `json:"message_seq"`
	// Index is the pass number: 0 is the automatic first pass, 1 the second
	// (chained from pass 0), and so on.
	Index int `json:"index"`
	// Source is the pass this chains from; -1 = the original message.
	Source int `json:"source"`
	// Content is the rewritten markdown (KindVariant only).
	Content string `json:"content,omitempty"`
	// HTML is the server-rendered markdown of Content, so the live client
	// renders the variant exactly as /view would (KindVariant only).
	HTML string `json:"html,omitempty"`
	// Error is set when the pass failed; Content is then empty (KindVariant
	// only).
	Error string `json:"error,omitempty"`
	// PromptVersion is the humanize prompt revision that produced this pass.
	PromptVersion string `json:"prompt_version,omitempty"`
}

// SessionSummary is one row of the session list (GET /api/sessions). ID and
// CreatedAt are always present; Preview is the first user message truncated to
// a single line, or empty when the session has no messages yet.
type SessionSummary struct {
	ID        string `json:"id"`
	CreatedAt int64  `json:"created_at"`
	// Name is the session's custom display name ("" when none is set; the
	// sidebar falls back to Preview). Omitted from the JSON when empty.
	Name    string `json:"name,omitempty"`
	Preview string `json:"preview,omitempty"`
	// ArchivedAt is the epoch-ms time the session was archived, or 0 when it
	// is active. Omitted from the JSON for active sessions so the sidebar
	// response stays terse.
	ArchivedAt int64 `json:"archived_at,omitempty"`
	// Running is true while a turn is in progress in this session (its user
	// message committed, its completion marker not yet committed). The sidebar
	// shows it as a run/idle icon so the user can tell at a glance which of
	// several chats is busy and which is waiting for a reply. Omitted from the
	// JSON when false (the common idle case), keeping the response terse; a
	// client reads a missing value as idle.
	Running bool `json:"running,omitempty"`
}

// SessionsResponse is returned by GET /api/sessions, newest first. The server
// is the source of truth for which sessions exist; a client (e.g. the web
// sidebar) renders these instead of keeping its own registry.
type SessionsResponse struct {
	Sessions []SessionSummary `json:"sessions"`
	// Archived is the number of archived sessions, sent along with the active
	// list so the sidebar can label a folder it has not loaded. Archived rows
	// themselves come from a second request, one page at a time.
	Archived int `json:"archived_count,omitempty"`
	// More reports that another page of archived sessions follows this one.
	More bool `json:"more,omitempty"`
}

// BuiltinPrefix marks a skill whose body is compiled into the binary rather
// than read from a SKILL.md on disk. The server ships as a single binary with
// no skill files in its build, so built-in skills use Path = BuiltinPrefix +
// Name and the dispatcher resolves the body from memory. It lives here — the
// package every skill owner and consumer already imports — so the built-in
// skill packages (plain-language, editing-remote-files, handoff) and the
// exec/tools plumbing share one sentinel.
const BuiltinPrefix = "builtin:"

// Skill is the metadata for one discovered skill, as reported by an execution
// provider. Name and Description are what the model sees in the load_skill
// tool; Path is where the provider reads the full SKILL.md body from when the
// model asks to load it — except for built-in skills (Path prefixed with
// BuiltinPrefix, e.g. the plain-language prompt), whose body is compiled into
// the binary and served from memory, because the server build has no skill
// files. Path is never shown to the model.
type Skill struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	Path        string `json:"path"`
}

// CLI is one command-line tool a provider declares available in its
// environment, loaded from the provider's ~/.porter/clis.json manifest. Name
// is the binary the model should invoke via the shell tool; Description is a
// one-line hint ("Graphite stack management (submit, split, restack, up/down)").
// CLIs are shown in the model's environment message as shell-usable tools;
// they are not tools in their own right.
type CLI struct {
	Name        string `json:"name"`
	Description string `json:"description"`
}

// MCPTool is one tool an MCPServer exposes, as discovered at connect time.
type MCPTool struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"inputSchema,omitempty"`
}

// MCPServer is the metadata a provider reports for an MCP server it hosts —
// e.g. a laptop-only server reachable only from the provider's machine (a
// corporate VPN). The server-side hub uses it to list the server in FindMCP
// and to route CallMCP down the provider's exec channel, so the server's
// credentials never leave the provider. Tools are the server's tool list as
// discovered when the provider connected.
type MCPServer struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	// Host is the execution host that serves this server (the provider's id),
	// shown in FindMCP so the model knows where the call will run.
	Host   string    `json:"host,omitempty"`
	Status string    `json:"status,omitempty"` // "ok" | "error" | "pending"
	Error  string    `json:"error,omitempty"`
	Tools  []MCPTool `json:"tools,omitempty"`
}

// ExecContext is the environment an execution provider reports when it
// connects: what system it runs on, the working directory, files there, the
// skills it can load, the CLI tools it declares available, and the MCP
// servers it hosts. The server injects it into the model's context and
// exposes a load_skill tool backed by the reported skills, so the model knows
// where commands will run and what skills exist without guessing. ID/Name
// identify the reporting client so the server can attach the context to the
// right registry entry; the REPL posts its context before opening the exec
// connection, so these fields are how the context finds its client.
type ExecContext struct {
	ID     string `json:"id,omitempty"`
	Name   string `json:"name,omitempty"`
	System string `json:"system"`
	CWD    string `json:"cwd"`
	// GitNote is a short warning about the sandbox's git checkouts, rendered in
	// the model's environment message. A sandbox provisioned as a git worktree
	// shares one object store and one .git/shallow file with its parent repo,
	// so a --depth fetch there makes the parent shallow for every worktree and
	// breaks git merge-base. The host fills the note when a root is a linked
	// worktree; it is empty when there is nothing shared to warn about.
	GitNote string `json:"git_note,omitempty"`
	// Repos lists the local git repositories the provider can sandbox
	// sessions in (a git worktree per session). Execution hosts discover the
	// repos under the user's home directory and report them so the web UI's
	// "new chat on" picker can offer them; the list is not part of the model's
	// environment message.
	Repos  []string `json:"repos,omitempty"`
	Files  []string `json:"files"`
	Skills []Skill  `json:"skills"`
	// CLIs lists the command-line tools the provider declares available (from
	// ~/.porter/clis.json), rendered in the model's environment message as
	// tools to run via shell. Not part of the load_skill surface.
	CLIs []CLI `json:"clis,omitempty"`
	// MCPServers lists the MCP servers this provider hosts (executed on the
	// provider's machine), so the server-side hub can expose them through
	// FindMCP and route CallMCP down this provider's exec channel. Empty when
	// the provider hosts none.
	MCPServers []MCPServer `json:"mcp_servers,omitempty"`
	// Instance identifies the process that reported this context: the host
	// agent's per-process id, so the server can tell a reconnect (same
	// instance) from a second process claiming the same host id (different
	// instance, rejected). Empty for clients that don't identify themselves
	// (legacy binaries, tests).
	Instance string `json:"instance,omitempty"`
	// PID is the reporting process's OS process id, surfaced in host-conflict
	// errors so the user knows which process to stop.
	PID int `json:"pid,omitempty"`
}

// ExecClient describes one execution provider a session can run tools with:
// the local server process (always present) or a connected remote client.
// Name is a human-readable label (e.g. the client's hostname), shown in the
// picker; ID is the stable identity the selector addresses.
type ExecClient struct {
	ID        string       `json:"id"`
	Name      string       `json:"name,omitempty"`
	Kind      string       `json:"kind"` // "local" | "remote" (future: "cloud")
	Connected bool         `json:"connected"`
	Context   *ExecContext `json:"context,omitempty"`
}

// ExecStatus describes a session's execution provider state. Connected
// reports whether the active provider is a remote execution client; Kind is
// "remote" when one is active, else "local". Context is the environment the
// active provider reported (the local server's own context when local is
// active). ActiveID is the id of the active provider ("local" for the server
// process), and Clients is the full registry of providers the selector
// renders — local plus every connected remote client.
type ExecStatus struct {
	Connected bool         `json:"connected"`
	Kind      string       `json:"kind"`
	Context   *ExecContext `json:"context,omitempty"`
	ActiveID  string       `json:"active_id,omitempty"`
	Clients   []ExecClient `json:"clients,omitempty"`
}

// ExecSelectRequest is the body of POST /api/sessions/{id}/exec/select. ID is
// the execution client to make active; "local" selects the server process.
type ExecSelectRequest struct {
	ID string `json:"id"`
}
