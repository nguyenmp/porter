package session

import (
	"context"
	"errors"
	"fmt"
	"log"
	"sort"
	"strconv"
	"strings"
	"time"

	"porter/internal/api"
	"porter/internal/db"
)

// provisionTimeout bounds how long creating a session waits for a host to
// provision its execution provider. A connected host responds in well under a
// second for an empty sandbox, and git worktree creation on a
// large repo can take tens of seconds; the bound covers both while still
// surfacing a dead host promptly (a timeout is non-fatal: the session is
// created with a warning and the provider attaches whenever it arrives). It
// is a var so tests can shorten it.
var provisionTimeout = 60 * time.Second

// host is one persistent execution agent (e.g. on a laptop) that can
// provision execution contexts for sessions. It is machine-level — a single
// connection serves any number of sessions — and is the roadmap's Execution
// Host: provisioning creates an execution environment (a sandbox on the host)
// and returns an Execution Provider for one session. ch is the host's exec
// subscription, the channel provision requests are sent down; it stays live
// while the host is connected. ctx is the base environment the host reported
// (system, default working directory, files, skills), shown in the web UI's
// "new chat on" picker.
type host struct {
	id        string
	name      string
	kind      string // "host"
	ch        chan api.HostRequest
	ctx       *api.ExecContext
	connected bool
	// conn is the token of the connection that owns this registration (set by
	// RegisterHost, matched by UnregisterHost). A superseded connection — one
	// replaced by a newer registration for the same host id — carries a
	// different token, so its disconnect cannot unregister the newer host.
	conn string
	// instance identifies the host agent process that owns this registration
	// (sent by the agent on connect). A second process claiming the same host
	// id while this host is connected is rejected, so two agents can never
	// silently shadow each other.
	instance string
}

// pendingProvision tracks one session's request for a provider on a host,
// from the moment the server pushes the provision request until the host's
// provider registers (RegisterExec resolves it) or the host reports failure.
// done closes when the provider registers; err is set when provisioning
// failed. The map lives on the Store (keyed by provider id) because both the
// host channel (Store-owned) and the session's RegisterExec (server-called)
// resolve it. Every provision is a sandbox on the host (a container directory,
// with worktrees when repos were requested), so every registered provision is
// recorded in st.sandboxes and released when the session ends.
type pendingProvision struct {
	providerID string
	sessionID  string
	hostID     string
	done       chan struct{}
	err        error
}

// sandbox is one session's provisioned sandbox on a host, recorded once the
// provider registers so a later ReleaseSession can tell that host to tear it
// down.
type sandbox struct {
	hostID     string
	providerID string
}

// RegisterHost adds a connected execution host to the registry. A connecting
// host is upserted by id (re-registering after a reconnect updates it in
// place); an id-less host (legacy or tests) gets a generated one. instance
// identifies the host agent process: a reconnect from the same process (same
// instance) upserts in place, while a second process claiming the same host
// id while the first is still connected is rejected with an error, so two
// agents can never silently shadow each other. It returns a per-connection
// token that must be passed to UnregisterHost: only the connection that owns
// the current registration can remove it, so a superseded connection
// (replaced by a newer registration for the same host id) cannot unregister
// the newer host. A base context posted before the connection
// (pendingHostCtx) attaches here when its instance matches.
func (st *Store) RegisterHost(ch chan api.HostRequest, id, name, kind, instance string) (string, error) {
	st.mu.Lock()
	defer st.mu.Unlock()
	if id == "" {
		st.hostSeq++
		id = fmt.Sprintf("host-%d", st.hostSeq)
	}
	if h, ok := st.hosts[id]; ok && h.connected && h.instance != instance {
		return "", duplicateHostError(h)
	}
	h, ok := st.hosts[id]
	if !ok {
		h = &host{id: id}
		st.hosts[id] = h
	}
	h.name = name
	h.kind = kind
	if h.kind == "" {
		h.kind = "host"
	}
	h.instance = instance
	h.ch = ch
	h.connected = true
	st.connSeq++
	h.conn = fmt.Sprintf("conn-%d", st.connSeq)
	if ctx, ok := st.pendingHostCtx[id]; ok && ctx.Instance == instance {
		h.ctx = ctx
		delete(st.pendingHostCtx, id)
	}
	return h.conn, nil
}

// duplicateHostError builds the message rejecting a second host agent that
// claims an already-connected host id: it names the connected host, the
// process id of the agent that owns it (when one was reported), and the fix.
func duplicateHostError(h *host) error {
	msg := fmt.Sprintf("another execution host is already connected as %q", h.id)
	if h.ctx != nil && h.ctx.PID > 0 {
		msg += fmt.Sprintf(" (PID %d)", h.ctx.PID)
	}
	msg += "; stop it or set PORTER_HOST_ID"
	return errors.New(msg)
}

// UnregisterHost removes the host registration owned by the given connection
// token (returned by RegisterHost) and fails its in-flight provisions, so a
// session waiting on a host that dropped is told promptly instead of hanging
// until the timeout. A token from a superseded connection is a no-op: the
// newer registration for that host id stays. The host's per-session providers
// are not touched: they hold their own exec connections and reconnect
// independently.
func (st *Store) UnregisterHost(conn string) {
	st.mu.Lock()
	defer st.mu.Unlock()
	var victim *host
	for _, h := range st.hosts {
		if h.conn == conn {
			victim = h
			break
		}
	}
	if victim == nil {
		return
	}
	delete(st.hosts, victim.id)
	for pid, p := range st.pending {
		if p.hostID == victim.id {
			delete(st.pending, pid)
			p.err = errors.New("execution host disconnected")
			close(p.done)
		}
	}
	// The host's per-session sandboxes are deliberately NOT dropped here: the
	// mapping is what lets a chat reconnect to its sandbox when the host comes
	// back, and it lives (persisted) until the chat is archived. Each sandbox's
	// provider holds its own exec connection and pauses/reconnects on its own.
}

// SetHostContext stores the base environment context a connected execution
// host reported (system, default working directory, files, skills). Like a
// client's exec context, it is keyed by the host's id and attaches when the
// host registers (or updates a registered host in place); it is what the "new
// chat on" picker shows. A context from a process other than the one that
// owns the host registration (different instance) is rejected: it must not
// clobber the connected host's reported environment, or a second agent could
// overwrite the first's context even though its exec connection was refused.
func (st *Store) SetHostContext(ctx api.ExecContext) error {
	st.mu.Lock()
	defer st.mu.Unlock()
	id := ctx.ID
	if h, ok := st.hosts[id]; ok {
		if h.instance != ctx.Instance {
			return duplicateHostError(h)
		}
		h.ctx = &ctx
		return nil
	}
	// The context can arrive before the host connection registers (the agent
	// posts it before opening the connection, like the REPL); hold it for the
	// next RegisterHost with that id.
	if st.pendingHostCtx == nil {
		st.pendingHostCtx = map[string]*api.ExecContext{}
	}
	st.pendingHostCtx[id] = &ctx
	return nil
}

// Hosts returns a summary of every registered execution host, for the web
// UI's "new chat on" picker. Disconnected hosts are included with
// Connected=false so the UI can show them greyed out.
func (st *Store) Hosts() []api.HostSummary {
	st.mu.Lock()
	defer st.mu.Unlock()
	out := make([]api.HostSummary, 0, len(st.hosts))
	for _, h := range st.hosts {
		out = append(out, api.HostSummary{
			ID:        h.id,
			Name:      h.name,
			Kind:      h.kind,
			Connected: h.connected,
			Context:   h.ctx,
		})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

// Provision asks the connected execution host with the given id to create an
// execution environment (a provider) for the session, and waits — bounded by
// provisionTimeout or ctx — for the host's provider to register. The provider
// auto-activates on registration (a connecting provider takes over, matching a
// REPL client), so the first message in a session created "on" a host runs
// there. It returns an error when the host is unknown or disconnected, when
// the host reports a provisioning failure, or on timeout; in every failure
// case the session keeps its local fallback and the provider attaches
// whenever (if ever) it arrives.
func (st *Store) Provision(ctx context.Context, sessionID, hostID string, req api.HostRequest) error {
	st.mu.Lock()
	h, ok := st.hosts[hostID]
	if !ok || !h.connected || h.ch == nil {
		st.mu.Unlock()
		return fmt.Errorf("execution host %q is not connected", hostID)
	}
	// Provider ids are minted from a ledger that lives in the database
	// (providers.id, AUTOINCREMENT), so a server restart or archived chats can
	// never cause one to be reused — a sandbox folder on the host keeps its
	// id's name for as long as it exists, and a new provision must never claim
	// that name.
	seq, err := st.persist.MintProvider(hostID, sessionID)
	if err != nil {
		st.mu.Unlock()
		return fmt.Errorf("mint provider id: %w", err)
	}
	req.Kind = "provision"
	req.ProviderID = fmt.Sprintf("%s-provider-%d", hostID, seq)
	req.SessionID = sessionID
	p := &pendingProvision{providerID: req.ProviderID, sessionID: sessionID, hostID: hostID, done: make(chan struct{})}
	st.pending[req.ProviderID] = p
	ch := h.ch
	st.mu.Unlock()

	select {
	case ch <- req:
	case <-ctx.Done():
		st.dropProvision(req.ProviderID)
		log.Printf("provision %s for %s on %s: cancelled before the host took it: %v", req.ProviderID, sessionID, hostID, ctx.Err())
		return ctx.Err()
	}

	select {
	case <-p.done:
		if p.err != nil {
			return p.err
		}
		return nil
	case <-ctx.Done():
		st.dropProvision(req.ProviderID)
		log.Printf("provision %s for %s on %s: cancelled: %v", req.ProviderID, sessionID, hostID, ctx.Err())
		return ctx.Err()
	case <-time.After(provisionTimeout):
		st.dropProvision(req.ProviderID)
		log.Printf("provision %s for %s on %s: timed out after %s", req.ProviderID, sessionID, hostID, provisionTimeout)
		return fmt.Errorf("execution host %q did not provision a provider within %s", hostID, provisionTimeout)
	}
}

// dropProvision removes a pending provision without resolving it (ctx
// cancelled or timed out). The host may still register the provider later; a
// RegisterExec for an id with no pending provision is a plain registration.
func (st *Store) dropProvision(providerID string) {
	st.mu.Lock()
	delete(st.pending, providerID)
	st.mu.Unlock()
}

// ProvisionRegistered resolves a pending provision whose provider just
// registered on its session (the host opened the exec connection). It is
// called by the server after RegisterExec, so the session-create wait returns
// as soon as the provider is live and active. Every provision is sandboxed,
// so the registration is recorded — in memory and in the persister, so a
// server restart can reconnect the chat to its sandbox — and the chat is
// marked sandboxed so the pause rule applies to it.
//
// hostID is the host id the exec connection reported; it is "" for a plain
// client such as the REPL. A host provider that registers with no pending
// provision — a reconnect after a restart, or a registration that arrives
// after its pending entry was dropped by a timeout or a cancel — also records
// the mapping, when the chat is live, unarchived, and has no sandbox yet.
func (st *Store) ProvisionRegistered(sessionID, providerID, hostID string) {
	st.mu.Lock()
	p, ok := st.pending[providerID]
	switch {
	case ok && p.sessionID == sessionID:
		delete(st.pending, providerID)
		close(p.done)
		hostID = p.hostID
	case ok:
		st.mu.Unlock()
		log.Printf("provision: %s registered for %s, but its pending provision is for %s; ignored", providerID, sessionID, p.sessionID)
		return
	case hostID == "":
		st.mu.Unlock()
		log.Printf("provision: %s registered for %s with no pending provision; ignored", providerID, sessionID)
		return
	default:
		ses, live := st.sessions[sessionID]
		if !live || ses.Archived() {
			st.mu.Unlock()
			log.Printf("provision: %s registered for %s, which is not a live chat; ignored", providerID, sessionID)
			return
		}
		if _, mapped := st.sandboxes[sessionID]; mapped {
			st.mu.Unlock()
			log.Printf("provision: %s registered for %s, which already has a sandbox; nothing to change", providerID, sessionID)
			return
		}
	}
	st.sandboxes[sessionID] = &sandbox{hostID: hostID, providerID: providerID}
	st.mu.Unlock()

	// Best-effort: a failed persist only loses the mapping across a restart
	// (the folder is then refused and cleaned up on the next host restart),
	// never the live registration.
	if err := st.persist.SaveSandbox(sessionID, hostID, providerID); err != nil {
		log.Printf("record sandbox for %s: %v", sessionID, err)
	}
	if ses, ok := st.Get(sessionID); ok {
		ses.setSandbox(providerID, hostID)
	}
	log.Printf("sandbox: %s recorded for %s on host %s", providerID, sessionID, hostID)
}

// ReleaseSession tears down a session's execution environments when the
// session is archived: it removes the chat's server-local sandbox folder (if
// it has one) and tells the execution host that provisioned its sandbox to
// tear that down too (if it had one). Both halves are best-effort and
// non-blocking: the session is already gone from the user's flow, so a missed
// release (host disconnected, channel full) only leaks the sandbox until the
// next cleanup — the host's offer/refuse flow on its next restart, or the
// server's startup GC — never blocks or fails the archive. The persisted host
// mapping is removed so the chat is no longer host-sandboxed; the local
// sandbox flag is kept, so a later unarchive recreates the folder rather than
// running the chat in the server's working directory. Idempotent: a session
// with no recorded environments is a no-op.
func (st *Store) ReleaseSession(sessionID string) {
	// Release the server-local folder first: every chat created since local
	// sandboxing owns one, whether or not a host also provisioned a sandbox.
	if ses, ok := st.Get(sessionID); ok {
		st.removeLocalSandbox(ses)
	}
	st.mu.Lock()
	sb, ok := st.sandboxes[sessionID]
	if !ok {
		st.mu.Unlock()
		return
	}
	delete(st.sandboxes, sessionID)
	h, ok := st.hosts[sb.hostID]
	var ch chan api.HostRequest
	if ok && h.connected && h.ch != nil {
		ch = h.ch
	}
	providerID := sb.providerID
	st.mu.Unlock()

	if ses, ok := st.Get(sessionID); ok {
		ses.clearSandbox()
	}
	// Best-effort: a failed delete only leaks the mapping until the next
	// server restart rebuilds it from the same row.
	if err := st.persist.DeleteSandbox(sessionID); err != nil {
		log.Printf("forget sandbox for %s: %v", sessionID, err)
	}
	if ch == nil {
		return
	}
	select {
	case ch <- api.HostRequest{Kind: "release", ProviderID: providerID, SessionID: sessionID}:
	default: // host channel full: the host will reconnect; the offer/refuse flow cleans up
	}
}

// Reprovision rebuilds a session's execution environment from scratch. It
// tears down the environment the chat has now — the server-local folder and
// any host sandbox — and builds a fresh one: on hostID when a host is named,
// or a new server-local folder when hostID is "" or "local". Use it to move a
// chat to a different host, or to rebuild a sandbox that was released when the
// chat was archived. The teardown is best-effort (like an archive release),
// and a host build that fails returns the reason so the caller can show it.
func (st *Store) Reprovision(ctx context.Context, sessionID, hostID string, repos []api.RepoRef) error {
	ses, ok := st.Get(sessionID)
	if !ok {
		return db.ErrNotFound
	}
	// Drop the old environment first, so the fresh one never runs beside a
	// stale sandbox (two worktrees of the same repo, or two folders).
	st.ReleaseSession(sessionID)
	if hostID == "" || hostID == "local" {
		st.recreateLocalSandbox(ses)
		return nil
	}
	return st.Provision(ctx, sessionID, hostID, api.HostRequest{Repos: repos})
}

// HostProviderError resolves a pending provision as failed: the host could
// not create the requested environment. The session keeps its local fallback
// and the waiting create request gets the host's error.
func (st *Store) HostProviderError(hostID, providerID, msg string) error {
	st.mu.Lock()
	defer st.mu.Unlock()
	p, ok := st.pending[providerID]
	if !ok {
		return fmt.Errorf("unknown provision %q", providerID)
	}
	delete(st.pending, providerID)
	p.err = fmt.Errorf("provision failed: %s", msg)
	close(p.done)
	return nil
}

// OfferSandboxes answers an execution host's startup offer: the host lists the
// sandbox folders it found on disk (by provider id), and the server says which
// still belong to live, unarchived chats (keep, naming the chat) and which are
// dead (refuse). A folder with no mapping row is kept when the provider ledger
// says it was minted for a live, unarchived chat that has no sandbox yet. The
// host reconnects the kept sandboxes and cleans up the refused ones.
func (st *Store) OfferSandboxes(hostID string, providers []string) ([]api.SandboxVerdict, error) {
	st.mu.Lock()
	defer st.mu.Unlock()
	h, ok := st.hosts[hostID]
	if !ok || !h.connected {
		return nil, fmt.Errorf("execution host %q is not connected", hostID)
	}
	out := make([]api.SandboxVerdict, 0, len(providers))
	for _, pid := range providers {
		v := api.SandboxVerdict{ProviderID: pid}
		reason := "no mapping"
		for sessionID, sb := range st.sandboxes {
			if sb.hostID != hostID || sb.providerID != pid {
				continue
			}
			if ses, ok := st.sessions[sessionID]; ok && !ses.Archived() {
				v.Keep = true
				v.SessionID = sessionID
				reason = "keep for " + sessionID
			} else {
				reason = "chat " + sessionID + " is archived"
			}
			break
		}
		if !v.Keep && reason == "no mapping" {
			if sid, ok := st.adoptSandbox(hostID, pid); ok {
				v.Keep = true
				v.SessionID = sid
				reason = "keep for " + sid + " (adopted from the provider ledger)"
			}
		}
		log.Printf("sandbox offer on %s: %s %s", hostID, pid, reason)
		out = append(out, v)
	}
	return out, nil
}

// adoptSandbox links an offered folder with no mapping row to the chat the
// provider ledger records for its id, when that chat is live, unarchived, and
// has no sandbox yet. It records the mapping and marks the chat sandboxed.
// st.mu must be held.
func (st *Store) adoptSandbox(hostID, providerID string) (string, bool) {
	seq, ok := providerSeq(hostID, providerID)
	if !ok {
		return "", false
	}
	sessionID, err := st.persist.ProviderChat(hostID, seq)
	if err != nil {
		log.Printf("sandbox offer: look up %s in the provider ledger: %v", providerID, err)
		return "", false
	}
	if sessionID == "" {
		return "", false
	}
	ses, ok := st.sessions[sessionID]
	if !ok || ses.Archived() {
		return "", false
	}
	if _, mapped := st.sandboxes[sessionID]; mapped {
		return "", false
	}
	st.sandboxes[sessionID] = &sandbox{hostID: hostID, providerID: providerID}
	if err := st.persist.SaveSandbox(sessionID, hostID, providerID); err != nil {
		log.Printf("record sandbox for %s: %v", sessionID, err)
	}
	ses.setSandbox(providerID, hostID)
	return sessionID, true
}

// providerSeq returns the ledger number of a provider id minted for hostID.
func providerSeq(hostID, providerID string) (int64, bool) {
	prefix := hostID + "-provider-"
	if !strings.HasPrefix(providerID, prefix) {
		return 0, false
	}
	n, err := strconv.ParseInt(strings.TrimPrefix(providerID, prefix), 10, 64)
	if err != nil || n <= 0 {
		return 0, false
	}
	return n, true
}
