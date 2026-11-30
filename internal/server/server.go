// Package server owns conversation state and runs the agent loop behind a small
// HTTP API. Clients are stateless: they create a session, append user messages,
// poll history, and subscribe to an event bus. Sessions serialize their own
// history (single writer per session) and pace turn execution through a queue,
// so the server is the serialization point for every conversation.
package server

import (
	"bytes"
	"context"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"html/template"
	"io"
	"io/fs"
	"log"
	"net/http"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/go-chi/chi/v5"

	"porter/internal/api"
	"porter/internal/asset"
	"porter/internal/config"
	"porter/internal/db"
	"porter/internal/imagegen"
	"porter/internal/llm"
	"porter/internal/mcp"
	mdr "porter/internal/render"
	"porter/internal/session"
)

//go:embed web
var webFS embed.FS

// mustSub returns an fs.FS rooted at sub within webFS, panicking on failure.
// webFS is embedded at build time, so the only failure mode is a typo in the
// subdirectory name, which should fail loudly at startup.
func mustSub(fsys embed.FS, dir string) fs.FS {
	sub, err := fs.Sub(fsys, dir)
	if err != nil {
		panic(err)
	}
	return sub
}

// nl2br converts newlines to <br> tags after HTML-escaping. Used in the view
// template to render plaintext (user messages) with line breaks. It is a thin
// wrapper over mdr.Plaintext so the template and the live SSE stream share
// one implementation; returns template.HTML so the template engine does not
// double-escape the output.
func nl2br(s string) template.HTML {
	return template.HTML(mdr.Plaintext(s))
}

// renderMarkdown converts markdown text to HTML via the shared render package.
// It returns template.HTML so the template engine does not re-escape the
// already-safe goldmark output. The same mdr.Markdown is used on the live
// SSE stream, so a message looks identical whether it streamed in or was
// rendered from history on load.
func renderMarkdown(s string) template.HTML {
	return template.HTML(mdr.Markdown(s))
}

// fmtMs renders a duration in milliseconds: tenths of a second below 10s,
// whole seconds up to 59s, then "1m5s" with the minutes counted on past an
// hour (72m5s), so a label never stops at 120s. Matches the live client's
// fmtDur.
func fmtMs(ms int64) string {
	if ms <= 0 {
		return "0s"
	}
	tenths := (ms + 50) / 100 // rounded tenths, so 9.96s shows as 10s
	if tenths < 100 {
		return fmt.Sprintf("%.1fs", float64(tenths)/10)
	}
	total := (ms + 500) / 1000 // rounded whole seconds
	if total < 60 {
		return fmt.Sprintf("%ds", total)
	}
	return fmt.Sprintf("%dm%ds", total/60, total%60)
}

// fmtDur renders a tool-run duration for the view (start..end epoch-ms).
func fmtDur(start, end int64) string {
	if end <= start || start == 0 {
		return "0s"
	}
	return fmtMs(end - start)
}

// fmtRate renders a tokens/second figure from a token count and a generation
// duration, or "" when no rate is meaningful (no output or no duration). Whole
// numbers at/above 10 tok/s, one decimal below, matching the live client.
func fmtRate(out int, ms int64) string {
	if ms <= 0 || out <= 0 {
		return ""
	}
	tps := float64(out) / (float64(ms) / 1000)
	if tps >= 10 {
		return fmt.Sprintf("%d tok/s", int(tps+0.5))
	}
	return fmt.Sprintf("%.1f tok/s", tps)
}

// genMeta is the turn/reply metadata fragment appended to a token line once a
// generation span and its output tokens are known: " · 14.2s · 12 tok/s". It
// is "" when either is missing, so token lines on old or partial data render
// unchanged. Mirrored by genMeta in the web client for live parity.
func genMeta(ms int64, out int) string {
	if ms <= 0 || out <= 0 {
		return ""
	}
	return " · " + fmtMs(ms) + " · " + fmtRate(out, ms)
}

// contextMeta is the history-size fragment appended to a turn footer:
// " · context 8423 tokens", the token count of the conversation as of the
// turn's last request (its prompt plus its completion). "" when the turn
// reported no usage, so partial or old footers render unchanged. Mirrored by
// contextMeta in the web client for live parity.
func contextMeta(n int) string {
	if n <= 0 {
		return ""
	}
	return fmt.Sprintf(" · context %d tokens", n)
}

// fmtClock renders a server epoch-ms timestamp as local wall-clock time for the
// view's reload summary tooltip.
func fmtClock(ms int64) string {
	if ms <= 0 {
		return ""
	}
	return time.UnixMilli(ms).Format("15:04:05")
}

// toolExitCode extracts the exit-status line the shell tool appends to its
// output ("exit code: 0") and returns it in the summary label form
// ("exit_code: 0"). It returns "" when the result carries no such line (e.g. a
// tool that failed before it started), so the status can be omitted. Mirrored
// by exitCodeLabel in the web client so live and reload render identically.
func toolExitCode(result string) string {
	s := strings.TrimSpace(result)
	if i := strings.LastIndexByte(s, '\n'); i >= 0 {
		s = s[i+1:]
	}
	s = strings.TrimSpace(s)
	code := strings.TrimPrefix(s, "exit code: ")
	if code == s {
		return "" // no "exit code: " prefix on the final line
	}
	return "exit_code: " + code
}

// argsSnippet flattens a tool call's JSON arguments into the short single-line
// form used on the tool-call/result summary, truncating past 60 chars with an
// ellipsis. Porter's own contract fields (porter_action_description,
// porter_timeout_seconds) are dropped: the description is shown separately via
// toolPurpose, and the timeout is an execution detail, so the snippet is the
// tool's real arguments only. Malformed (still-streaming) JSON falls back to
// the raw text. Mirrors argsSnippet in the web client so live and reload
// render identically.
func argsSnippet(args string) string {
	s := args
	var in map[string]any
	if err := json.Unmarshal([]byte(args), &in); err == nil && in != nil {
		delete(in, llm.ArgPorterDescription)
		delete(in, llm.ArgPorterTimeout)
		// SetEscapeHTML(false) keeps ">" and "&" as the model wrote them. The
		// default encoder turns "2>&1" into "2\u003e\u00261", which is unreadable
		// in a one-line header.
		var b bytes.Buffer
		enc := json.NewEncoder(&b)
		enc.SetEscapeHTML(false)
		if err := enc.Encode(in); err == nil {
			s = strings.TrimSuffix(b.String(), "\n")
		}
	}
	flat := strings.Join(strings.Fields(s), " ")
	if len(flat) > 60 {
		return flat[:60] + "…"
	}
	return flat
}

// prettyJSON indents a tool call's JSON arguments for the code block under the
// call's summary. Arguments are stored single-line as the model emitted them,
// so a multi-field call is unreadable without indentation. Only whitespace is
// added: key order and value spelling are the model's own, and the input is
// returned unchanged when it does not parse (e.g. a call from before the
// contract required JSON). Mirrors prettyJSON in the web client so live and
// reload render identically.
func prettyJSON(s string) string {
	var buf bytes.Buffer
	if err := json.Indent(&buf, []byte(s), "", "  "); err != nil {
		return s
	}
	return buf.String()
}

// toolPurpose extracts the porter_action_description from a tool call's
// arguments — the one-sentence goal the model wrote for this call — so a
// summary can read "shell — check whether the build server is up" instead of
// dumping raw arguments. Returns "" when the arguments have no parseable
// description (e.g. a call from before the field was required).
func toolPurpose(args string) string {
	var in struct {
		Description string `json:"porter_action_description"`
	}
	if err := json.Unmarshal([]byte(args), &in); err != nil {
		return ""
	}
	return strings.TrimSpace(in.Description)
}

// fmtBytes renders a byte count as a short human-readable size for the
// tool-output badge ("1.0 MB", "1.5 KB", "512 B"). Mirrored by fmtBytes in the
// web client so live and reload render identically.
func fmtBytes(n int) string {
	switch {
	case n >= 1<<30:
		return fmt.Sprintf("%.1f GB", float64(n)/(1<<30))
	case n >= 1<<20:
		return fmt.Sprintf("%.1f MB", float64(n)/(1<<20))
	case n >= 1<<10:
		return fmt.Sprintf("%.1f KB", float64(n)/(1<<10))
	default:
		return fmt.Sprintf("%d B", n)
	}
}

// tokenLine renders a turn's token usage for display. When the provider
// reported cache hits, the input split is shown explicitly so cache savings are
// visible: "(X cached + Y miss in, Z out tokens)". Otherwise it is the plain
// "(N in, M out tokens)" line. It is the single Go source of truth for the
// format; the web client mirrors it in JS for the live stream.
func tokenLine(cached, uncached, output int) string {
	if cached > 0 {
		return fmt.Sprintf("(%d cached + %d miss in, %d out tokens)", cached, uncached, output)
	}
	return fmt.Sprintf("(%d in, %d out tokens)", uncached, output)
}

var templates = template.Must(template.New("").Funcs(template.FuncMap{
	"nl2br":          nl2br,
	"renderMarkdown": renderMarkdown,
	"dur":            fmtDur,
	"clock":          fmtClock,
	"toolExitCode":   toolExitCode,
	"argsSnippet":    argsSnippet,
	"prettyJSON":     prettyJSON,
	"toolPurpose":    toolPurpose,
	"tokenLine":      tokenLine,
	"contextMeta":    contextMeta,
	"fmtBytes":       fmtBytes,
	"genMeta":        genMeta,
	"imageURL":       imageURL,
	"add1":           func(n int) int { return n + 1 },
}).ParseFS(webFS, "web/*.tmpl"))

// imageURL marks an attached image's location as safe to put in an <img src>.
// An attachment is now a published asset path, but a message written before
// images became assets can still hold a data URL, and html/template strips
// `data:` URLs from src attributes by default (it replaces them with
// #ZgotmplZ). This helper covers both forms, so an older message still renders.
//
// It is safe because these locations are built on the server from bytes the
// server itself inspected (see readImageUpload) or validated segments (see
// Store.AssetFilePath): the media type comes from the file's own bytes, only
// raster image types are accepted, and a path can never escape the asset root.
// The browser renders a picture and never a script. SVG, which can carry
// script, is not accepted.
func imageURL(u string) template.URL {
	return template.URL(u)
}

// pageData is the data passed to every page template.
type pageData struct {
	Title   string
	Session string
	Seq     uint64
	// Running and Queue seed the connection/turn status indicator at render
	// time, so a page loaded mid-turn (or with turns queued) shows the correct
	// state before the SSE stream catches it up.
	Running bool
	Queue   int
	// TotalCached/TotalUncached/TotalOutput seed the session-total line below
	// the input box at page render. They are the session's accumulated usage
	// across completed turns; live turn_completed markers carry the
	// authoritative updated totals, which the client sets (never adds) from.
	TotalCached   int
	TotalUncached int
	TotalOutput   int
	// Archived reports whether the current session is archived, so the chat
	// page's archive/restore button can render the correct initial state
	// before any JS runs.
	Archived bool
	// Name is the session's custom display name ("" when none is set).
	// Preview is the single-line first-message preview — the fallback when no
	// name is set, and what the rename input falls back to when cleared. The
	// template renders Name, else Preview, else the session id: the same chain
	// the sidebar uses.
	Name    string
	Preview string
}

// ToolRunInfo carries the display details of one tool call for the view,
// looked up by call_id so a committed role-"tool" result message can render the
// tool name and arguments it shares with its calling assistant message.
type ToolRunInfo struct {
	Name      string
	Arguments string
}

// viewFooter is one turn's outcome for the view: the aggregated token usage
// and, when any of the turn's queries failed, the error (or when the user
// stopped the turn, Stopped). It is rendered after the turn's final message,
// matching where the live client appends it on turn_completed. UserSeq (the
// turn's user-message seq) tags the element so the live client can dedup its
// own render against what /view produced.
type viewFooter struct {
	UserSeq       uint64
	CachedInput   int
	UncachedInput int
	Output        int
	// GenMs is the turn's total model "busy" time (sum over its assistant
	// messages of FinishedAt-StartedAt); with Output it renders the turn's
	// tokens/second meta on the footer.
	GenMs int64
	// ContextTokens is the history size at the end of the turn — the turn's
	// last request's prompt plus its completion — rendered as the footer's
	// "context N tokens" fragment.
	ContextTokens int
	Error         string
	Stopped       bool
}

// viewItem is one element of the rendered history: either a committed message
// or a turn footer placed after the turn's final message. Precomputing the
// interleaving on the server keeps the template a simple flat range and
// guarantees a reload renders the turn outcomes in the same positions the live
// stream does.
type viewItem struct {
	Message *llm.ChatMessage
	// Seq is the message's bus seq, tagged on the rendered element so the
	// live client can attach humanize variant tabs to the right message.
	Seq    uint64
	Footer *viewFooter
}

// viewData is passed to the view fragment template. Items is the session's
// committed history interleaved with turn footers; Tools maps each tool
// call_id to its name/arguments so tool results render with their call context.
type viewData struct {
	Items []viewItem
	Tools map[string]ToolRunInfo
	// Iframes maps the call_id of each committed render_iframe result to its
	// display spec, so the view can draw those results as expanded sandboxed
	// iframes (the same way the live client does) instead of collapsed code.
	Iframes map[string]iframeView
	// Variants maps an assistant message's bus seq to its completed humanize
	// passes, so the view renders the same variant tabs the live stream does.
	Variants map[uint64][]db.Variant
	// MoreBefore is the user-message seq where the next older chunk of history
	// ends, or 0 when this chunk reaches the start of the session. The page
	// renders it as a marker and loads that chunk when the reader scrolls up.
	MoreBefore uint64
}

// iframeView is the display spec of one render_iframe tool result: which
// published asset to show and how tall to make it.
type iframeView struct {
	Src    string
	Height int
}

// Server owns the LLM client and all sessions.
type Server struct {
	addr   string
	client *llm.Client
	store  *session.Store
	// stopRefresh ends the background MCP retry loop on Close.
	stopRefresh context.CancelFunc
}

// New validates cfg and builds a Server with its own LLM client and session
// store, opening the server-owned session database at porter.db in the working
// directory, loading every persisted session so history, the session list, and
// bus positions survive restarts, and loading the MCP hub from porter.mcp.json
// so sessions can serve MCP tools. Each session resolves its own execution
// provider at runtime, defaulting to local execution.
func New(cfg config.Config) (*Server, error) {
	return newServer(cfg, "porter.db", "porter.mcp.json")
}

// newServer is New with explicit database and MCP config paths, so tests (and
// future configuration) can point the server at a database other than
// ./porter.db and skip or redirect MCP loading.
func newServer(cfg config.Config, dbPath, mcpPath string) (*Server, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	d, err := db.Open(dbPath)
	if err != nil {
		return nil, err
	}
	// Load the MCP hub before serving: each configured server's tool list is
	// fetched once at boot and cached in memory (see mcp.Load). A missing
	// config file is fine — no MCP — while a malformed one fails startup like
	// a bad env. Credentials live only here, on the server.
	hub, err := mcp.Load(mcpPath, nil)
	if err != nil {
		_ = d.Close()
		return nil, err
	}
	client := llm.NewClient(cfg, nil)
	store := session.NewStore(d, hub)
	// Server-local chats run in per-chat sandbox folders beside the database
	// (<db dir>/.porter/sandboxes/session_<id>), mirroring execution-host
	// sandboxes, so a chat created through the web UI never works directly in
	// the server's working directory (e.g. /data in the container). Beside
	// the database means the folders live on whatever volume persists the DB.
	// The server opens ./porter.db from its working directory, so the root
	// resolves to ./porter.db's directory.
	store.SetSandboxRoot(localSandboxRoot(dbPath))
	// Published assets (publish_asset) live beside the database too, under
	// .porter/assets, on the same volume that persists the DB.
	store.SetAssetRoot(localAssetRoot(dbPath))
	// A message names an image by its hosted asset URL, but the model provider
	// cannot reach this server, so the client turns each URL into inline bytes
	// when it builds a request (see llm.ResolveImage).
	client.ResolveImage = store.AssetDataURL
	// The image model the generate_image tool calls. It usually sits behind the
	// same gateway and key as the chat model, under a different model name; an
	// unset piece of the image settings falls back to the chat setting.
	if model, baseURL, apiKey, ok := cfg.Image(); ok {
		store.SetImageClient(imagegen.NewClient(baseURL, apiKey, model, nil))
	}
	if err := store.Load(client); err != nil {
		_ = d.Close()
		return nil, fmt.Errorf("load persisted sessions: %w", err)
	}
	// A server that was down at load (a gateway still starting, say) is
	// retried in the background, so it joins without a restart.
	rctx, stopRefresh := context.WithCancel(context.Background())
	go hub.RunRefresh(rctx, mcp.RefreshInterval)
	return &Server{addr: cfg.Addr, client: client, store: store, stopRefresh: stopRefresh}, nil
}

// localSandboxRoot returns the server's per-chat sandbox root for a database
// at dbPath: the database's directory plus .porter/sandboxes. A database with
// no directory component (e.g. an in-memory test DB) yields no root, which
// disables local sandboxing for that server.
func localSandboxRoot(dbPath string) string {
	if dbPath == "" || dbPath == ":memory:" {
		return ""
	}
	abs, err := filepath.Abs(dbPath)
	if err != nil {
		return ""
	}
	return filepath.Join(filepath.Dir(abs), ".porter", "sandboxes")
}

// localAssetRoot returns the server's asset root for a database at dbPath:
// the database's directory plus .porter/assets. Like localSandboxRoot, a
// database with no directory component yields no root, which disables asset
// publishing for that server.
func localAssetRoot(dbPath string) string {
	if dbPath == "" || dbPath == ":memory:" {
		return ""
	}
	abs, err := filepath.Abs(dbPath)
	if err != nil {
		return ""
	}
	return filepath.Join(filepath.Dir(abs), ".porter", "assets")
}

// Close stops the session schedulers and closes the session database. It is
// used on shutdown and by tests that simulate a restart.
func (s *Server) Close() {
	if s.stopRefresh != nil {
		s.stopRefresh()
	}
	s.store.Close()
}

// ListenAndServe serves the API until the process stops.
func (s *Server) ListenAndServe() error {
	return http.ListenAndServe(s.addr, s.Handler())
}

// Handler returns the HTTP routes as an http.Handler.
func (s *Server) Handler() http.Handler {
	r := chi.NewRouter()
	r.Get("/", s.handleIndex)
	r.Head("/", s.handleHead)
	// Static assets for the web UI (vendored client libraries). webFS embeds
	// the whole web/ directory, so markdown-it ships inside the binary; /web/*
	// serves it with the directory prefix stripped.
	r.Handle("/web/*", http.StripPrefix("/web/", http.FileServer(http.FS(mustSub(webFS, "web")))))
	// Published session assets (publish_asset): files the model moved to the
	// server so it can show them in a reply. The URL publish_asset returns is
	// relative to this route, so <img> and <iframe> references to it work from
	// any device that can reach the server. The store validates every segment
	// before any file is touched.
	r.Get("/assets/sessions/{id}/{asset_id}/{filename}", s.handleAsset)
	r.Get(api.SessionsPath, s.handleList)
	r.Get(api.SessionsStreamPath, s.handleSessionsStream)
	r.Post(api.SessionsPath, s.handleCreate)
	r.Post(api.SessionMessagesPath, s.handleAppend)
	r.Get(api.SessionHistoryPath, s.handleHistory)
	r.Get(api.SessionViewPath, s.handleView)
	r.Get(api.SessionEventsPath, s.handleEvents)
	r.Get(api.SessionStreamPath, s.handleStream)
	r.Get(api.SessionRunsPath, s.handleRuns)
	r.Get(api.SessionLivePath, s.handleLive)
	r.Get(api.SessionExecPath, s.handleExec)
	r.Post(api.SessionExecResultPath, s.handleExecResult)
	r.Post(api.SessionCancelPath, s.handleCancel)
	r.Post(api.SessionStopPath, s.handleStop)
	r.Post(api.SessionArchivePath, s.handleArchive)
	r.Post(api.SessionUnarchivePath, s.handleUnarchive)
	r.Post(api.SessionSandboxPath, s.handleSandbox)
	r.Post(api.SessionRenamePath, s.handleRename)
	r.Post(api.SessionHumanizePath, s.handleHumanize)
	r.Post(api.SessionExecContextPath, s.handleExecContext)
	r.Get(api.SessionExecStatusPath, s.handleExecStatus)
	r.Post(api.SessionExecSelectPath, s.handleExecSelect)
	r.Get(api.HostsPath, s.handleHosts)
	r.Get(api.HostExecPath, s.handleHostExec)
	r.Post(api.HostContextPath, s.handleHostContext)
	r.Post(api.HostProviderErrorPath, s.handleHostProviderError)
	r.Post(api.SandboxOfferPath, s.handleSandboxOffer)
	return r
}

// flushWriter flushes after every Write so streamed events reach the client the
// moment they are produced, rather than when the handler returns.
type flushWriter struct {
	w http.ResponseWriter
}

func (f flushWriter) Write(p []byte) (int, error) {
	n, err := f.w.Write(p)
	if err == nil {
		if fl, ok := f.w.(http.Flusher); ok {
			fl.Flush()
		}
	}
	return n, err
}

// handleAsset serves a published session asset: publish_asset stored the file
// under the asset root and returned this URL, and the model embeds the URL in
// a reply as <img src> (or, for HTML, passes it to render_iframe). The store
// validates the session, asset id, and filename segments before any file is
// touched, so this handler only ever serves a real published file. Headers
// are set deliberately: a browser never sniffs past the declared type, and an
// HTML or SVG asset gets a sandboxing CSP even when opened directly in a tab,
// so content the model produced can never script the porter origin.
func (s *Server) handleAsset(w http.ResponseWriter, r *http.Request) {
	id := chi.URLParam(r, "id")
	assetID := chi.URLParam(r, "asset_id")
	filename := chi.URLParam(r, "filename")
	path, err := s.store.AssetFilePath(id, assetID, filename)
	if err != nil {
		http.Error(w, "asset not found", http.StatusNotFound)
		return
	}
	mime := asset.MimeType(filename)
	h := w.Header()
	h.Set("Content-Type", mime)
	h.Set("X-Content-Type-Options", "nosniff")
	h.Set("Cache-Control", "private, max-age=31536000, immutable")
	if mime == "text/html; charset=utf-8" || mime == "image/svg+xml" {
		// Scripts still run (allow-scripts) but the document gets an opaque
		// origin: no same-origin cookies, storage, or access to the parent.
		h.Set("Content-Security-Policy", "sandbox allow-scripts")
	}
	http.ServeFile(w, r, path)
}

// handleList returns every live session, newest first, for the web sidebar.
// The server is the source of truth for which sessions exist, so a client can
// render the list from here instead of keeping its own registry.
// archivedPageSize is the default number of archived sessions one page holds.
const archivedPageSize = 50

// handleList serves the sidebar's session list. Archived sessions outnumber
// active ones by a wide margin and the sidebar keeps them folded away, so a
// normal refresh returns the active rows plus the archived count, and asking
// for ?archived=1 returns one page of archived rows instead, newest archive
// first, with before=<archived_at> paging back.
func (s *Server) handleList(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	all := s.store.List()
	if r.URL.Query().Get("archived") != "1" {
		active := make([]api.SessionSummary, 0, len(all))
		archived := 0
		for _, sum := range all {
			if sum.ArchivedAt != 0 {
				archived++
				continue
			}
			active = append(active, sum)
		}
		_ = json.NewEncoder(w).Encode(api.SessionsResponse{Sessions: active, Archived: archived})
		return
	}
	limit := archivedPageSize
	if v := r.URL.Query().Get("limit"); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 {
			http.Error(w, "bad limit", http.StatusBadRequest)
			return
		}
		limit = n
	}
	before := int64(0)
	if v := r.URL.Query().Get("before"); v != "" {
		n, err := strconv.ParseInt(v, 10, 64)
		if err != nil {
			http.Error(w, "bad before", http.StatusBadRequest)
			return
		}
		before = n
	}
	paged := make([]api.SessionSummary, 0, len(all))
	for _, sum := range all {
		if sum.ArchivedAt != 0 {
			paged = append(paged, sum)
		}
	}
	sort.Slice(paged, func(i, j int) bool { return paged[i].ArchivedAt > paged[j].ArchivedAt })
	page := make([]api.SessionSummary, 0, limit)
	for _, sum := range paged {
		if before > 0 && sum.ArchivedAt >= before {
			continue
		}
		if len(page) == limit {
			_ = json.NewEncoder(w).Encode(api.SessionsResponse{Sessions: page, More: true})
			return
		}
		page = append(page, sum)
	}
	_ = json.NewEncoder(w).Encode(api.SessionsResponse{Sessions: page})
}

// ssePingInterval is how often a stream with nothing to say writes a comment
// line, and ssePingComment is that line. A proxy in front of the server cuts a
// response that stays silent past its write idle timeout (Caddy's default is a
// minute), which would end the browser's stream in the middle of a quiet turn.
// A comment line keeps the response moving, and EventSource drops comments
// before they reach the page, so a ping never shows up in the chat.
var (
	ssePingInterval = 20 * time.Second
	ssePingComment  = []byte(": ping\n\n")
)

// handleSessionsStream streams a "sessions" event whenever the session list's
// visible state changes (a turn starts or ends, or a chat is created,
// archived, unarchived, or renamed), so the web sidebar refreshes live
// instead of polling. The event carries no data — the client re-reads
// GET /api/sessions on each one — and the first event is sent on connect so a
// client that missed a change while disconnected catches up immediately.
// A ping comment line goes out every ssePingInterval, so a proxy in front of
// the server does not cut a quiet stream.
func (s *Server) handleSessionsStream(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	fw := flushWriter{w}
	ch, stop := s.store.WatchList()
	defer stop()
	ping := func() bool {
		_, err := fw.Write([]byte("event: sessions\ndata: {}\n\n"))
		return err == nil
	}
	if !ping() {
		return
	}
	tick := time.NewTicker(ssePingInterval)
	defer tick.Stop()
	for {
		select {
		case <-r.Context().Done():
			return
		case <-tick.C:
			if _, err := fw.Write(ssePingComment); err != nil {
				return
			}
		case <-ch:
			if !ping() {
				return
			}
		}
	}
}

// handleCreate makes a new session and returns its id, history, and resume
// seq. When the request names an execution host ({"host": "macbook"}), the
// server asks that host to provision an execution context for the session and
// waits (bounded) for its provider to register, so the first message in a
// chat created "on" a host runs there. A provisioning failure is not fatal:
// the session is returned with a Warning and keeps its local fallback until
// the host's provider (if ever) connects.
func (s *Server) handleCreate(w http.ResponseWriter, r *http.Request) {
	req, err := readCreateRequest(r)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	ses, err := s.store.Create(s.client)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	warning := ""
	if req.Host != "" && req.Host != "local" {
		if err := s.store.Provision(r.Context(), ses.ID(), req.Host, api.HostRequest{
			Repos: req.Repos,
		}); err != nil {
			warning = fmt.Sprintf("could not create execution context on %s: %v", req.Host, err)
		}
	}
	snap := ses.Snapshot()
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(api.SessionInfo{
		ID:      ses.ID(),
		History: snap.History,
		Seq:     snap.Seq,
		Warning: warning,
	})
}

// readCreateRequest extracts the optional create body from either a JSON body
// (api.CreateRequest) or a form-encoded body ("host" field), matching
// handleAppend's dual-format handling so the HTMX new-chat form can post
// directly without a JS shim.
func readCreateRequest(r *http.Request) (api.CreateRequest, error) {
	var req api.CreateRequest
	ct := r.Header.Get("Content-Type")
	if strings.HasPrefix(ct, "application/x-www-form-urlencoded") {
		if err := r.ParseForm(); err != nil {
			return req, fmt.Errorf("invalid form: %w", err)
		}
		req.Host = r.PostForm.Get("host")
		// Repos arrive as repeated repo= fields (one per row in the new-chat
		// form), each with an optional branch= field aligned by index — the
		// form posts rows in order, so repo[i] pairs with branch[i]. Rows
		// with an empty repo are skipped (their branch goes with them), so
		// blank rows never shift the pairing. Every host provision is
		// sandboxed; with no repos the sandbox is empty.
		repos := r.PostForm["repo"]
		branches := r.PostForm["branch"]
		for i, repo := range repos {
			repo = strings.TrimSpace(repo)
			if repo == "" {
				continue
			}
			ref := api.RepoRef{Path: repo}
			if i < len(branches) {
				ref.Branch = strings.TrimSpace(branches[i])
			}
			req.Repos = append(req.Repos, ref)
		}
		return req, nil
	}
	if r.Body == nil {
		return req, nil
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil && err != io.EOF {
		return req, fmt.Errorf("invalid create request: %w", err)
	}
	return req, nil
}

// handleAppend queues a user message for the session's scheduler. It accepts
// JSON (api.AppendRequest), multipart form data (the web UI's composer, whose
// "images" file fields carry attachments), and form-encoded ("content" field)
// bodies so HTMX forms can post directly without a JS shim. Live updates reach
// the page over the SSE stream, so nothing else is needed here beyond accepting
// the message.
func (s *Server) handleAppend(w http.ResponseWriter, r *http.Request) {
	ses, ok := s.store.Get(chi.URLParam(r, "id"))
	if !ok {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	content, images, err := s.readAppendContent(r, chi.URLParam(r, "id"))
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	// An image on its own is a valid message ("look at this"); a message with
	// neither text nor images is not.
	if strings.TrimSpace(content) == "" && len(images) == 0 {
		http.Error(w, "empty message", http.StatusBadRequest)
		return
	}
	// Chatting with an archived session pulls it out of archive: sending any
	// message unarchives it server-side, so every client (web, REPL, script)
	// gets the same behavior with no per-client logic. The DB write is
	// fail-fast; a failure surfaces as 500 rather than silently leaving the
	// session archived while the message queues.
	if ses.Archived() {
		if err := s.store.Unarchive(ses.ID()); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
	}
	// A sandboxed chat whose host is offline is paused: it refuses new
	// messages instead of running them on the server's filesystem (a different
	// environment whose file changes the sandbox would never see). The user
	// can still opt out by selecting a provider by hand (e.g. local).
	if reason := ses.PausedReason(); reason != "" {
		http.Error(w, reason, http.StatusConflict)
		return
	}
	ses.Enqueue(content, images)
	w.WriteHeader(http.StatusAccepted)
}

// readAppendContent extracts the user's message — its text and any attached
// images — from the request body. The shape depends on the Content-Type:
// multipart form data from the web UI's composer, form-encoded from a plain
// HTMX form, or JSON from a scripted client.
//
// An uploaded file is published as an asset here, so the committed message
// names the picture by its hosted URL instead of carrying megabytes of inline
// bytes. A server with no asset store cannot attach images, so it fails with a
// clear reason rather than dropping the bytes silently.
func (s *Server) readAppendContent(r *http.Request, sessionID string) (string, []llm.ImagePart, error) {
	ct := r.Header.Get("Content-Type")
	if strings.HasPrefix(ct, "multipart/form-data") {
		// Keep small parts in memory; larger ones spill to a temp file, which
		// the server removes when the request ends.
		if err := r.ParseMultipartForm(maxImageBytes); err != nil {
			return "", nil, fmt.Errorf("invalid form: %w", err)
		}
		uploads, err := readUploadedImages(r)
		if err != nil {
			return "", nil, err
		}
		images, err := s.publishUploads(sessionID, uploads)
		if err != nil {
			return "", nil, err
		}
		return r.FormValue("content"), images, nil
	}
	if strings.HasPrefix(ct, "application/x-www-form-urlencoded") {
		if err := r.ParseForm(); err != nil {
			return "", nil, fmt.Errorf("invalid form: %w", err)
		}
		return r.PostForm.Get("content"), nil, nil
	}
	var req api.AppendRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		return "", nil, fmt.Errorf("invalid request: %w", err)
	}
	for _, img := range req.Images {
		if err := checkImageURL(img.URL); err != nil {
			return "", nil, err
		}
	}
	return req.Content, req.Images, nil
}

// publishUploads stores each uploaded picture as an asset and returns the image
// parts naming them. The parts carry the asset URL, not the bytes; the LLM
// client turns that URL back into inline bytes when it builds a request.
func (s *Server) publishUploads(sessionID string, uploads []imageUpload) ([]llm.ImagePart, error) {
	images := make([]llm.ImagePart, 0, len(uploads))
	for _, up := range uploads {
		url, err := s.store.PublishAsset(sessionID, up.Name, up.Data)
		if err != nil {
			return nil, fmt.Errorf("attach image %s: %w", up.Name, err)
		}
		images = append(images, llm.ImagePart{Name: up.Name, URL: url})
	}
	return images, nil
}

// handleHumanize starts a manual plain-language pass on a committed assistant
// message (the "+" button in the web UI). It validates the message exists and
// is humanizable, then returns 202 — the pass runs in the background and the
// client tracks it via variant_started / variant_ready envelopes on the bus.
func (s *Server) handleHumanize(w http.ResponseWriter, r *http.Request) {
	ses, ok := s.store.Get(chi.URLParam(r, "id"))
	if !ok {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	seq, err := strconv.ParseUint(chi.URLParam(r, "seq"), 10, 64)
	if err != nil {
		http.Error(w, "invalid message seq", http.StatusBadRequest)
		return
	}
	if err := ses.HumanizeMessage(seq); err != nil {
		http.Error(w, err.Error(), http.StatusNotFound)
		return
	}
	w.WriteHeader(http.StatusAccepted)
}

// handleHistory returns the session's authoritative history and seq.
func (s *Server) handleHistory(w http.ResponseWriter, r *http.Request) {
	ses, ok := s.store.Get(chi.URLParam(r, "id"))
	if !ok {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(ses.Snapshot())
}

// handleRuns returns the session's in-flight tool runs plus the server's clock,
// so a client that connects or reconnects mid-run can reconstruct running
// blocks with server-accurate elapsed times.
func (s *Server) handleRuns(w http.ResponseWriter, r *http.Request) {
	ses, ok := s.store.Get(chi.URLParam(r, "id"))
	if !ok {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(api.RunsResponse{
		Now:  time.Now().UnixMilli(),
		Runs: ses.Runs(),
	})
}

// handleLive returns the session's in-flight LLM stream tail — every live LLM
// envelope since the last commit, plus the newest live position. It is the
// stream counterpart of /runs: a client that rendered /view mid-turn (wiping
// the live bubble the SSE tail had already built) re-seeds its streaming
// assistant view from here, so a reload catches the active turn immediately
// instead of waiting for the turn's next commit.
func (s *Server) handleLive(w http.ResponseWriter, r *http.Request) {
	ses, ok := s.store.Get(chi.URLParam(r, "id"))
	if !ok {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	seq, events := ses.Live()
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(api.LiveResponse{Seq: seq, Events: events})
}

// sseEventLine formats one envelope as an SSE event line.
func sseEventLine(env api.Envelope) []byte {
	data, _ := json.Marshal(env)
	return []byte(fmt.Sprintf("event: %s\ndata: %s\n\n", env.Kind, data))
}

// handleStream subscribes a client to the session's event bus, replaying from
// the caller's `since` then streaming live as Server-Sent Events. Each
// envelope is sent as an SSE event whose event name is the envelope kind and
// whose data is the JSON-encoded envelope. A ping comment line goes out every
// ssePingInterval, so a proxy in front of the server does not cut a stream that
// has nothing to say.
func (s *Server) handleStream(w http.ResponseWriter, r *http.Request) {
	ses, ok := s.store.Get(chi.URLParam(r, "id"))
	if !ok {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	since, _ := strconv.ParseUint(r.URL.Query().Get("since"), 10, 64)

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	fw := flushWriter{w}
	events := ses.From(r.Context(), since)
	tick := time.NewTicker(ssePingInterval)
	defer tick.Stop()
	for {
		select {
		case <-r.Context().Done():
			return
		case <-tick.C:
			if _, err := fw.Write(ssePingComment); err != nil {
				return
			}
		case env, ok := <-events:
			if !ok {
				return
			}
			if _, err := fw.Write(sseEventLine(env)); err != nil {
				return
			}
			if env.Kind == api.KindResync {
				return
			}
		}
	}
}

// handleEvents subscribes a client to the session's event bus, replaying from
// the caller's `since` then streaming live as NDJSON.
func (s *Server) handleEvents(w http.ResponseWriter, r *http.Request) {
	ses, ok := s.store.Get(chi.URLParam(r, "id"))
	if !ok {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	since, _ := strconv.ParseUint(r.URL.Query().Get("since"), 10, 64)

	w.Header().Set("Content-Type", "application/x-ndjson")
	w.WriteHeader(http.StatusOK)

	enc := json.NewEncoder(flushWriter{w})
	for env := range ses.From(r.Context(), since) {
		_ = enc.Encode(env)
		if env.Kind == api.KindResync {
			return
		}
	}
}

// Serve runs the server, logging the listen address.
func Serve(cfg config.Config) error {
	s, err := New(cfg)
	if err != nil {
		return err
	}
	log.Printf("porter server listening on %s", cfg.Addr)
	return s.ListenAndServe()
}

// handleExec registers a client as the session's execution provider and holds
// the connection open, pushing each tool call the agent makes down it as NDJSON.
// The client identifies itself on the connection (?id=&name=&kind=) so the
// session can register it as a named provider in its registry; a client that
// doesn't (legacy binaries) is registered under a server-generated id. The
// returned id is what the deferred UnregisterExec names, so the cleanup always
// removes exactly this registration.
func (s *Server) handleExec(w http.ResponseWriter, r *http.Request) {
	ses, ok := s.store.Get(chi.URLParam(r, "id"))
	if !ok {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	ch := make(chan api.ExecRequest, 8)
	q := r.URL.Query()
	id := ses.RegisterExec(ch, q.Get("id"), q.Get("name"), q.Get("kind"))
	// A provider that registers in response to a provision request (the
	// persistent host agent's flow) resolves the session-create wait; a
	// plain REPL connection has no pending provision and this is a no-op.
	s.store.ProvisionRegistered(ses.ID(), id)
	// Pass ch so a superseded registration's teardown cannot disconnect the
	// newer connection that replaced it (see UnregisterExec).
	defer ses.UnregisterExec(id, ch)

	w.Header().Set("Content-Type", "application/x-ndjson")
	// Advertise the framed exec-result format. A client that sees this may
	// frame its output upload, which lets it heartbeat through a quiet
	// command; one that does not keeps sending raw output, and handleExecResult
	// reads either.
	w.Header().Set(api.ExecResultFramingHeader, api.ExecResultFramingVersion)
	w.WriteHeader(http.StatusOK)
	// Flush the 200 now so the client's ServeExec sees the connection accepted
	// without waiting for the first tool call to arrive on the stream.
	if f, ok := w.(http.Flusher); ok {
		f.Flush()
	}

	enc := json.NewEncoder(flushWriter{w})
	for {
		select {
		case req := <-ch:
			if err := enc.Encode(req); err != nil {
				return
			}
		case <-r.Context().Done():
			return
		}
	}
}

// handleCancel cancels an in-flight tool run: the session stops the running
// command (killing a local process group or signalling a remote execution
// client) and ends the turn. It is the backend for the UI's Cancel button on a
// running tool block.
func (s *Server) handleCancel(w http.ResponseWriter, r *http.Request) {
	ses, ok := s.store.Get(chi.URLParam(r, "id"))
	if !ok {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	if err := ses.CancelRun(chi.URLParam(r, "call_id")); err != nil {
		http.Error(w, err.Error(), http.StatusNotFound)
		return
	}
	w.WriteHeader(http.StatusOK)
}

// handleStop aborts the session's currently running turn: the model stream is
// cancelled (committing any partial reply, marked interrupted), any running
// tool is stopped, and the turn ends with a stopped marker. It is the backend
// for the UI's Stop button.
func (s *Server) handleStop(w http.ResponseWriter, r *http.Request) {
	ses, ok := s.store.Get(chi.URLParam(r, "id"))
	if !ok {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	if err := ses.Stop(); err != nil {
		// No turn is running (idle or already finished): reject, mirroring
		// handleCancel's unknown-run behavior. The UI reconciles from the
		// turn_completed envelope, so a late click is harmless.
		http.Error(w, err.Error(), http.StatusNotFound)
		return
	}
	w.WriteHeader(http.StatusOK)
}

// handleArchive marks the session archived, folding it out of the active
// sidebar list into the Archived folder (most recently archived first). The
// chat itself is unaffected — history, running turns, and streaming all
// continue. For a session provisioned on an execution host as a worktree
// sandbox, archiving releases the sandbox: the host removes the worktree (so
// the repo does not accumulate abandoned sandboxes). Idempotent: archiving an
// already-archived session is a no-op success.
func (s *Server) handleArchive(w http.ResponseWriter, r *http.Request) {
	id := chi.URLParam(r, "id")
	if err := s.store.Archive(id); err != nil {
		if errors.Is(err, db.ErrNotFound) {
			http.Error(w, "session not found", http.StatusNotFound)
			return
		}
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	// Best-effort, non-blocking: the archive already succeeded; a missed
	// release (host offline) only leaves the sandbox folder until the host's
	// next offer, when the server refuses it and the host cleans it up.
	s.store.ReleaseSession(id)
	w.WriteHeader(http.StatusOK)
}

// handleUnarchive restores an archived session to the active list. It is the
// explicit backend for the chat page's Restore button; sending any message to
// an archived session unarchives it through the same store path. Idempotent.
func (s *Server) handleUnarchive(w http.ResponseWriter, r *http.Request) {
	if err := s.store.Unarchive(chi.URLParam(r, "id")); err != nil {
		if errors.Is(err, db.ErrNotFound) {
			http.Error(w, "session not found", http.StatusNotFound)
			return
		}
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	w.WriteHeader(http.StatusOK)
}

// handleSandbox rebuilds a session's execution environment: it releases the
// environment the chat has now and builds a fresh one on the host named in
// the body ("" or "local" for a new server-local folder). It unarchives an
// archived chat first, so "restore this chat and rebuild its sandbox" is one
// request. A host build that fails returns the reason with a 502, so the
// caller knows the environment is not there yet.
func (s *Server) handleSandbox(w http.ResponseWriter, r *http.Request) {
	id := chi.URLParam(r, "id")
	ses, ok := s.store.Get(id)
	if !ok {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	req, err := readReprovisionRequest(r)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	if ses.Archived() {
		if err := s.store.Unarchive(id); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
	}
	if err := s.store.Reprovision(r.Context(), id, req.Host, req.Repos); err != nil {
		if errors.Is(err, db.ErrNotFound) {
			http.Error(w, "session not found", http.StatusNotFound)
			return
		}
		http.Error(w, "could not recreate execution environment: "+err.Error(), http.StatusBadGateway)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(api.ReprovisionResponse{Host: req.Host})
}

// readReprovisionRequest parses the rebuild-environment body. It has the same
// shape as a create request — a host and optional repos — and accepts the same
// two encodings (JSON, or a form the web UI posts directly), so it reuses that
// reader.
func readReprovisionRequest(r *http.Request) (api.ReprovisionRequest, error) {
	create, err := readCreateRequest(r)
	return api.ReprovisionRequest{Host: create.Host, Repos: create.Repos}, err
}

// maxSessionName caps a custom session name so the sidebar and header stay
// single-line sane; longer names are silently truncated (matching the
// preview's silent truncation).
const maxSessionName = 200

// handleRename sets (or clears) the session's custom display name. Empty
// (after trimming) clears it back to the first-message preview. Names are
// display-only — the id stays the identity, so renaming never affects links,
// exec, or history — and renaming an archived session keeps it archived. The
// new name is broadcast live as session_renamed so every open client updates
// in place.
func (s *Server) handleRename(w http.ResponseWriter, r *http.Request) {
	var req api.RenameRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "invalid rename request", http.StatusBadRequest)
		return
	}
	name := strings.TrimSpace(req.Name)
	if rn := []rune(name); len(rn) > maxSessionName {
		name = string(rn[:maxSessionName])
	}
	if err := s.store.Rename(chi.URLParam(r, "id"), name); err != nil {
		if errors.Is(err, db.ErrNotFound) {
			http.Error(w, "session not found", http.StatusNotFound)
			return
		}
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	w.WriteHeader(http.StatusOK)
}

// handleExecResult streams a client's tool output back to the in-flight call.
func (s *Server) handleExecResult(w http.ResponseWriter, r *http.Request) {
	ses, ok := s.store.Get(chi.URLParam(r, "id"))
	if !ok {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	framed := r.Header.Get(api.ExecResultFramingHeader) == api.ExecResultFramingVersion
	if err := ses.ExecResult(chi.URLParam(r, "call_id"), r.Body, framed); err != nil {
		http.Error(w, err.Error(), http.StatusNotFound)
		return
	}
	w.WriteHeader(http.StatusOK)
}

// handleExecContext registers the environment context of the connected
// execution provider (system, working directory, files, skills). The REPL
// posts it when it connects so the session can inject it into the model
// and expose load_skill for the reported skills.
func (s *Server) handleExecContext(w http.ResponseWriter, r *http.Request) {
	ses, ok := s.store.Get(chi.URLParam(r, "id"))
	if !ok {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	var ctx api.ExecContext
	if err := json.NewDecoder(r.Body).Decode(&ctx); err != nil {
		http.Error(w, "invalid exec context: "+err.Error(), http.StatusBadRequest)
		return
	}
	ses.SetExecContext(ctx)
	w.WriteHeader(http.StatusOK)
}

// handleExecStatus returns the session's current execution provider status,
// so a client can show which provider is active (and swap in a new one)
// without polling the event bus.
func (s *Server) handleExecStatus(w http.ResponseWriter, r *http.Request) {
	ses, ok := s.store.Get(chi.URLParam(r, "id"))
	if !ok {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(ses.ExecStatus())
}

// handleExecSelect switches the session's active execution provider to the
// client named in the body ("local" for the server process). The deselected
// client stays connected, so it can be selected back without reconnecting. It
// is the backend for the web picker.
func (s *Server) handleExecSelect(w http.ResponseWriter, r *http.Request) {
	ses, ok := s.store.Get(chi.URLParam(r, "id"))
	if !ok {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	var req api.ExecSelectRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "invalid exec select: "+err.Error(), http.StatusBadRequest)
		return
	}
	if err := ses.SelectExec(req.ID); err != nil {
		http.Error(w, err.Error(), http.StatusNotFound)
		return
	}
	w.WriteHeader(http.StatusOK)
}

// render executes the named template with the given data and writes the result
// to w as text/html. It is the single entry point for page rendering; handlers
// pass template name and data, nothing else.
func render(w http.ResponseWriter, name string, data any) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	if err := templates.ExecuteTemplate(w, name, data); err != nil {
		// The response has likely already started streaming; log the error
		// rather than overwriting a partial write with http.Error.
		log.Printf("render %q: %v", name, err)
	}
}

// handleView renders a session's committed history as an HTML fragment. This is
// the target of the page's initial load: the chat div issues hx-get to this
// endpoint and swaps the returned innerHTML. Each turn's outcome (token usage,
// or an error) is derived from the persisted query records and interleaved
// after the turn's final message, so a full reload renders the same token and
// error lines the live stream produces — including after a server restart,
// when the live bus no longer holds the turn-completion markers.
func (s *Server) handleView(w http.ResponseWriter, r *http.Request) {
	ses, ok := s.store.Get(chi.URLParam(r, "id"))
	if !ok {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	ps, err := ses.Persisted()
	if err != nil {
		log.Printf("load session %s for view: %v", ses.ID(), err)
		http.Error(w, "internal error", http.StatusInternalServerError)
		return
	}
	// History renders in turn-sized chunks. The page loads the newest chunk and
	// prepends older ones as the reader scrolls up, so a long chat does not put
	// every message in the DOM at once. before is the user-message seq the chunk
	// on screen starts at (0 = the newest turns); limit is how many turns to
	// render (0 = all, which keeps earlier callers and tests whole).
	before := uint64(0)
	if v := r.URL.Query().Get("before"); v != "" {
		n, err := strconv.ParseUint(v, 10, 64)
		if err != nil {
			http.Error(w, "bad before", http.StatusBadRequest)
			return
		}
		before = n
	}
	limit := 0
	if v := r.URL.Query().Get("limit"); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 {
			http.Error(w, "bad limit", http.StatusBadRequest)
			return
		}
		limit = n
	}
	windowStart, windowEnd, moreBefore := 0, len(ps.Messages), uint64(0)
	if limit > 0 || before > 0 {
		starts := make([]int, 0, len(ps.Messages)) // index where each turn begins
		for i, m := range ps.Messages {
			if m.Role == "user" {
				starts = append(starts, i)
			}
		}
		// end is the turn index the window stops before: the turn holding
		// before when paging back, else the end of history.
		end := len(starts)
		if before > 0 {
			end = 0
			for i, si := range starts {
				if ps.Messages[si].Seq >= before {
					end = i
					break
				}
			}
		}
		first := 0
		if limit > 0 && end > limit {
			first = end - limit
		}
		if first < len(starts) {
			windowStart = starts[first]
			if first > 0 {
				moreBefore = ps.Messages[starts[first]].Seq
			}
		}
		if end < len(starts) {
			windowEnd = starts[end]
		}
	}

	turns := session.DeriveTurns(ps)
	turnByUser := make(map[uint64]session.Turn, len(turns))
	for _, t := range turns {
		turnByUser[t.UserSeq] = t
	}
	tools := make(map[string]ToolRunInfo, len(ps.Messages))
	items := make([]viewItem, 0, windowEnd-windowStart)
	var curTurn uint64 // the user-message seq of the turn currently open
	for i := windowStart; i < windowEnd; i++ {
		m := ps.Messages[i]
		if m.Role == "user" {
			curTurn = m.Seq
		}
		cm := m.ChatMessage
		items = append(items, viewItem{Message: &cm, Seq: m.Seq})
		for _, c := range m.ToolCalls {
			tools[c.ID] = ToolRunInfo{Name: c.Function.Name, Arguments: c.Function.Arguments}
		}
		// A turn ends at the last message before the next user message (or the
		// final message of history); render its footer there so a reload places
		// it exactly where the live turn_completed marker would.
		if i == len(ps.Messages)-1 || ps.Messages[i+1].Role == "user" {
			if t, ok := turnByUser[curTurn]; ok && (t.CachedInput > 0 || t.UncachedInput > 0 || t.Output > 0 || t.Error != "" || t.Stopped) {
				items = append(items, viewItem{Footer: &viewFooter{
					UserSeq:       t.UserSeq,
					CachedInput:   t.CachedInput,
					UncachedInput: t.UncachedInput,
					Output:        t.Output,
					GenMs:         t.GenMs,
					ContextTokens: t.ContextTokens,
					Error:         t.Error,
					Stopped:       t.Stopped,
				}})
			}
		}
	}
	variants := make(map[uint64][]db.Variant)
	for _, v := range ps.Variants {
		variants[v.MessageSeq] = append(variants[v.MessageSeq], v)
	}
	// Render_iframe tool results draw as expanded iframes, not collapsed code:
	// collect each committed one (its assistant-side tool call carries the
	// name; its own message carries the arguments) into a map the template
	// looks up by call_id. The agent validated src at call time, so this pass
	// only needs to skip anything malformed rather than re-validate deeply.
	iframes := make(map[string]iframeView)
	for i := windowStart; i < windowEnd; i++ {
		m := ps.Messages[i]
		if m.Role != "tool" {
			continue
		}
		t, ok := tools[m.ToolCallID]
		if !ok || t.Name != asset.IframeTool {
			continue
		}
		var a asset.IframeArgs
		if err := json.Unmarshal([]byte(t.Arguments), &a); err != nil || !strings.HasPrefix(a.Src, "/assets/sessions/") {
			continue
		}
		height := asset.DefaultIframeHeight
		if a.Height != nil && *a.Height >= 100 {
			height = *a.Height
		}
		iframes[m.ToolCallID] = iframeView{Src: a.Src, Height: height}
	}
	render(w, "view.tmpl", viewData{
		Items:      items,
		Tools:      tools,
		Iframes:    iframes,
		Variants:   variants,
		MoreBefore: moreBefore,
	})
}

// handleIndex serves the chat page. When no ?session= param is present it
// renders the empty state; creating a chat is now an explicit action (the New
// chat button posts to /api/sessions), not a side effect of visiting the page.
// When the param is present it renders the page directly and passes the current
// seq so the SSE stream can resume without a gap.
func (s *Server) handleIndex(w http.ResponseWriter, r *http.Request) {
	sessID := r.URL.Query().Get("session")
	if sessID == "" {
		render(w, "layout.tmpl", pageData{Title: "porter"})
		return
	}
	ses, ok := s.store.Get(sessID)
	if !ok {
		http.Error(w, "session not found", http.StatusNotFound)
		return
	}
	cached, uncached, output := ses.Totals()
	render(w, "layout.tmpl", pageData{
		Title:         "porter",
		Session:       sessID,
		Seq:           ses.Snapshot().Seq,
		Running:       ses.Running(),
		Queue:         ses.QueueDepth(),
		TotalCached:   cached,
		TotalUncached: uncached,
		TotalOutput:   output,
		Archived:      ses.Archived(),
		Name:          ses.Name(),
		Preview:       ses.Preview(),
	})
}

// handleHead answers HEAD / so the homepage can double as a liveness
// healthcheck. It mirrors the GET route's Content-Type header (per RFC 9110 a
// HEAD response must carry the same headers as the corresponding GET would)
// but skips the template render and session lookup entirely. The http server
// discards any body written on HEAD, so none is written here; the 200 is
// explicit so a proxy (e.g. Caddy) never sees an implicit zero-byte response
// as anything other than success.
func (s *Server) handleHead(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.WriteHeader(http.StatusOK)
}
