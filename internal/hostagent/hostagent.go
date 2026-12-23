// Package hostagent is the persistent execution host: a long-running process
// on a machine (e.g. a laptop) that connects to a porter server once and
// provisions execution contexts for any session on demand. Each provisioned
// context is an isolated sandbox — a container directory under the sandbox
// root, holding one git worktree per requested repo, or empty when no repo is
// named — that the host serves as that session's execution provider, so many
// chats can run on the same machine and repos without sharing state. It is
// the roadmap's Execution Host: a host creates an execution environment and
// returns an Execution Provider.
package hostagent

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"

	"porter/internal/api"
	"porter/internal/client"
	"porter/internal/config"
	"porter/internal/exec"
	"porter/internal/mcp"
	"porter/internal/tools"
)

// Run starts the persistent execution host agent and blocks until ctx is
// cancelled. The agent identifies itself by hostname (override with
// PORTER_HOST_ID), reports its working directory (the process cwd) and the
// git repositories it discovered under the user's home (for the web UI's
// "new chat on" picker), and reconnects to the server forever, provisioning a
// provider for every session the server asks for. Every provision is a fresh
// sandbox under ~/.porter/<hostID>/sandboxes/<providerID> (not configurable):
// with repos it holds one git worktree per requested repo, with none it is an
// empty directory. Each host id owns its own sandbox root, so hosts with
// different ids on one machine never touch each other's sandboxes, and a
// duplicate id is stopped by a per-id file lock before it can clean or serve.
// The host never executes in its own working directory. A restart never wipes
// the sandbox root: on (re)connect the host offers the folders it found to the
// server, which keeps the ones that still belong to live chats (they are
// reconnected to their chats) and refuses the dead ones (the host cleans those
// up).
func Run(ctx context.Context, cfg config.ClientConfig) error {
	c := client.New(cfg.ServerURL, client.BasicAuth{Username: cfg.Username, Password: cfg.Password})

	hostID := os.Getenv("PORTER_HOST_ID")
	if hostID == "" {
		if host, err := os.Hostname(); err == nil && host != "" {
			hostID = host
		} else {
			hostID = "porter-host"
		}
	}
	// Each host id owns a private state directory (~/.porter/<hostID>, see
	// hostDir) holding its lock and its sandbox root, so hosts with different
	// ids never contend — each locks its own directory. The lock is always
	// taken, not just for the default id, so a second agent claiming the same
	// id fails here with a clear message instead of cleaning the running
	// host's sandboxes or shadowing it on the server (the server also rejects
	// a duplicate registration, but failing locally is faster and clearer).
	// flock releases automatically when the process exits — even a SIGKILL —
	// so the lock never goes stale.
	unlock, err := lockHost(hostID)
	if err != nil {
		return err
	}
	defer unlock()
	// The host's working directory is reported to the server (and shown in the
	// web picker) so the user can see where the host process runs, but it is
	// never an execution target: every provision is a sandbox under the root
	// below, so the host never runs tools against its own working directory.
	cwd, err := os.Getwd()
	if err != nil {
		return fmt.Errorf("get host working directory: %w", err)
	}
	root := worktreeRoot(hostID)
	// No startup cleanup: sandboxes from a previous run are adopted (or
	// refused and cleaned up) through the offer/accept handshake once the host
	// connects. Deleting first would destroy the very state this feature
	// exists to reconnect.

	// Report the host's base environment so the web UI's "new chat on" picker
	// can show where this host runs, what skills it has, and the repos it can
	// sandbox chats in (discovered under the home directory). The context is
	// posted once each (re)connect is accepted, like the REPL's exec context,
	// so a failed post is retried on a live connection.
	env, err := exec.Discover(cwd)
	if err != nil {
		return fmt.Errorf("discover host environment: %w", err)
	}
	env.ID = hostID
	env.Name = hostID
	env.Repos = discoverRepos("")
	// The instance id identifies this process to the server, so a reconnect
	// (same instance) updates the host registration while a second process
	// claiming the same host id is rejected (the server answers 409 with a
	// message naming this process's pid — see Store.RegisterHost). It is
	// unique per process: host id + pid + a random suffix, so two agents on
	// the same machine (or two machines sharing a hostname) never collide.
	env.Instance = fmt.Sprintf("%s-%d-%x", hostID, os.Getpid(), randSuffix())
	env.PID = os.Getpid()

	// Load the host's own MCP servers — e.g. a laptop-only server behind a
	// corporate VPN — from ~/.porter/porter.mcp.json. The host serves these
	// servers' tool calls itself (CallMCP routed down this connection); the
	// porter server lists them via the host's reported environment. A
	// malformed config is logged and skipped: MCP is optional, and a broken
	// config must not take down the execution host.
	hub := mcp.New(nil)
	if home, err := os.UserHomeDir(); err == nil {
		mcpPath := filepath.Join(home, ".porter", "porter.mcp.json")
		log.Printf("execution host: loading MCP servers from %s", mcpPath)
		started := time.Now()
		hub, err = mcp.Load(mcpPath, nil)
		if err != nil {
			log.Printf("execution host: mcp config: %v (continuing without host MCP servers)", err)
			hub = mcp.New(nil)
		}
		log.Printf("execution host: MCP load finished in %s (%d server(s))",
			time.Since(started).Round(time.Millisecond), len(hub.Names()))
	}
	// Keep OAuth tokens alive while the host runs. Some servers issue a refresh
	// token that lives hours, not days, and a token is otherwise refreshed only
	// when a call needs it, so a host that sits idle overnight would lose one
	// that a restart could not recover.
	go hub.RunTokenRefresh(ctx, mcp.TokenRefreshInterval, mcp.TokenRefreshMargin)
	// Retry servers that were down when the host loaded, so a gateway that
	// boots after the host still joins without a restart.
	go hub.RunRefresh(ctx, mcp.RefreshInterval)
	if n := len(hub.Names()); n > 0 {
		log.Printf("execution host: serving %d MCP server(s): %s", n, strings.Join(hub.Names(), ", "))
	}

	env.MCPServers = hubSummary(hub, hostID)
	log.Printf("execution host %s: %s @ %s (%d skills, sandboxes in %s, %d repos, %d mcp servers)",
		hostID, env.System, env.CWD, len(env.Skills), root, len(env.Repos), len(env.MCPServers))

	prov := &provisioner{c: c, hostID: hostID, worktrees: root, serves: map[string]*serveState{}, mcp: hub}
	watcher := &sleepWatcher{}
	go watchSleep(ctx, watcher)
	for {
		if ctx.Err() != nil {
			return nil
		}
		log.Printf("execution host %s: connecting to %s", hostID, cfg.ServerURL)
		// The exec connection lives until the server drops it, ctx is
		// cancelled, or the machine wakes from a sleep that killed it (the
		// watcher cancels connCtx, ServeHost returns, and we re-register). A
		// fresh context per attempt keeps the watcher's cancel scoped to the
		// connection it interrupted.
		connCtx, cancelConn := context.WithCancel(ctx)
		watcher.set(cancelConn)
		err := c.ServeHost(connCtx, hostID, env.Instance, prov.provision, func() {
			log.Printf("execution host %s: connected", hostID)
			// Report the base environment now that the server has accepted the
			// connection, so a report that fails is retried while the server
			// is up. The report used to go out before the connect: a report
			// lost to a server restart then left the host registered with no
			// context, so the web picker offered no repos until the next
			// reconnect, which can be days away.
			go postContext(connCtx, c, hostID, env)
			// Offer the sandbox folders found on disk (minus the ones already
			// being served). Runs on its own goroutine so the exec read loop
			// below starts draining provisions immediately; the server answers
			// each folder, the kept ones are reconnected to their chats, and
			// the refused ones are cleaned up. Re-offered on every reconnect:
			// idempotent (already-serving folders are skipped), and it
			// self-heals an offer that failed while the server was down.
			go prov.offer(ctx)
		})
		cancelConn()
		watcher.set(nil)
		if err != nil {
			if ctx.Err() != nil {
				return nil
			}
			var dup *client.DuplicateHostError
			if errors.As(err, &dup) {
				// Another host agent owns this host id: fail loudly instead
				// of retrying forever and shadowing it (or being shadowed).
				return fmt.Errorf("execution host: %s", dup.Message)
			}
			log.Printf("execution host: connection dropped: %v", err)
		}
		select {
		case <-ctx.Done():
			return nil
		case <-time.After(time.Second):
		}
	}
}

// contextPostAttempts and contextPostDelay bound the retries for one
// connection's context report. A few tries cover a server that restarts under
// a live connection, and the cap keeps a server that stays down from being
// hit forever. The delay is a var so tests can shorten it.
const contextPostAttempts = 6

var contextPostDelay = 10 * time.Second

// postContext reports the host's base environment to the server and retries
// while the connection stays up. A failed report is not fatal: the host still
// serves its sandboxes, and the next connect reports the context again. The
// retries stop when the connection drops (ctx ends) or the attempts run out,
// so a server that is down for long is not hammered with reports.
func postContext(ctx context.Context, c *client.Client, hostID string, env api.ExecContext) {
	for attempt := 1; attempt <= contextPostAttempts; attempt++ {
		err := c.PostHostContext(ctx, hostID, env)
		if err == nil {
			return
		}
		if ctx.Err() != nil {
			return
		}
		log.Printf("execution host %s: context report failed (attempt %d of %d): %v",
			hostID, attempt, contextPostAttempts, err)
		select {
		case <-ctx.Done():
			return
		case <-time.After(contextPostDelay):
		}
	}
}

// sleepWatcher notices when this process was suspended by system sleep and
// cancels the in-flight connection to the server, so the reconnect loop
// re-registers right after wake instead of sitting on a socket that died
// while the machine slept (Wi-Fi dropped, or the proxy in front of the
// server reaped the idle connection). On macOS the monotonic clock
// (mach_absolute_time) freezes during sleep while the wall clock keeps
// advancing, so the gap between them is exactly how long the machine slept;
// the first tick after wake sees it and fires. On platforms whose monotonic
// clock keeps running across sleep (or when the sleep was too short to drop
// the connection) the watcher is a no-op.
type sleepWatcher struct {
	mu     sync.Mutex
	cancel context.CancelFunc // the current connection cycle's cancel, or nil
}

// set stores the cancel for the current connection cycle; nil clears it.
func (w *sleepWatcher) set(cancel context.CancelFunc) {
	w.mu.Lock()
	w.cancel = cancel
	w.mu.Unlock()
}

// wake cancels the current connection, if any. Cancelling a stale context
// whose ServeHost already returned is harmless — the loop makes a fresh
// context per attempt.
func (w *sleepWatcher) wake(slept time.Duration) {
	w.mu.Lock()
	cancel := w.cancel
	w.cancel = nil
	w.mu.Unlock()
	log.Printf("execution host: woke from sleep (%s); reconnecting", slept.Round(time.Second))
	if cancel != nil {
		cancel()
	}
}

// sleepGap returns how long the process was suspended between two samples:
// wallElapsed and monoElapsed are elapsed wall-clock and monotonic durations
// since a common baseline, taken at the same instant. While the system
// sleeps the wall clock keeps advancing but the monotonic clock freezes, so
// the gap is the sleep duration; awake (or when the wall clock jumps
// backwards, e.g. an NTP correction) it clamps to zero.
func sleepGap(wallElapsed, monoElapsed time.Duration) time.Duration {
	if d := wallElapsed - monoElapsed; d > 0 {
		return d
	}
	return 0
}

// watchSleep samples the wall and monotonic clocks until ctx is done and
// wakes the watcher whenever the machine slept long enough that the
// connection is likely gone. The threshold is a minute: a shorter nap rarely
// drops Wi-Fi or trips the proxy's idle-reap (typically ~60s), and firing on
// those would just churn reconnects. The baseline is re-taken every tick so
// a long sleep is reported once, not on every tick.
func watchSleep(ctx context.Context, w *sleepWatcher) {
	const (
		tick      = 10 * time.Second
		threshold = 60 * time.Second
	)
	now := time.Now()
	wall := now.UnixNano() // wall-clock baseline (UnixNano drops the monotonic reading)
	mono := now            // monotonic baseline (time.Since keeps the monotonic reading)
	t := time.NewTicker(tick)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			now := time.Now()
			if slept := sleepGap(time.Duration(now.UnixNano()-wall), now.Sub(mono)); slept > threshold {
				w.wake(slept)
			}
			wall = now.UnixNano()
			mono = now
		}
	}
}

// provisioner owns the host's per-session sandboxes and serves their tool
// calls. serves tracks active sandboxes by provider id so a release request
// can stop one and remove its directory. Every provision is sandboxed and
// tracked — there is no untracked plain working-directory mode.
type provisioner struct {
	c         *client.Client
	hostID    string
	worktrees string // this host's sandbox root (~/.porter/<hostID>/sandboxes)
	mu        sync.Mutex
	// offerMu serializes offers so two reconnect blips can never run the
	// offer/attach/gc sequence concurrently.
	offerMu sync.Mutex
	serves  map[string]*serveState
	mcp     *mcp.Hub // the host's own MCP servers, served on this machine
}

// serveState is one live sandbox: the context that bounds its serve loop
// (cancelled on release), the container directory (removed on release), and
// each worktree's repo/path/branch to tear down (empty for a sandbox with no
// repos).
type serveState struct {
	cancel    context.CancelFunc
	dir       string
	worktrees []worktreeRef
}

// provision handles one request from the server. Kind "release" tears down a
// sandbox the host created earlier. Kind "provision" creates the execution
// environment a session asked for and starts serving it as that session's
// execution provider. Every provision is a sandbox: a fresh container
// directory under ~/.porter/<hostID>/sandboxes/<providerID> that becomes the
// session's working directory. When the request names repos, the container
// holds one git worktree per repo (each a fresh branch porter/<providerID>,
// -2, -3... for later worktrees of the same repo, based at the repo's
// requested branch or HEAD), so many chats can work on the same repos without
// trampling each other and one chat can work across several at once. With no
// repos the container is empty — an isolated scratch directory the model can
// write into, never the host's own working tree. It returns an error only for
// internal failures — a bad request is reported to the server
// (PostHostProviderError) and the host connection keeps serving.
func (p *provisioner) provision(req api.HostRequest) error {
	if req.Kind == "release" {
		p.release(req)
		return nil
	}
	// A short timeout keeps one bad provision from stalling the host
	// connection's read loop (PostExecContext is quick, but never trust the
	// network; worktree creation on a large repo can take a moment).
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	// Every provision gets its own container directory under the sandbox root,
	// so the host's own working directory is never an execution target.
	sandboxDir := filepath.Join(p.worktrees, req.ProviderID)
	var extraRoots []string
	var wts []worktreeRef
	if len(req.Repos) > 0 {
		// A container holding one git worktree per requested repo, so the
		// session's working directory shows every repo as a sibling and the
		// model can work across them. Resolving and branch/directory naming
		// live in provisionWorktrees; on any failure the worktrees created so
		// far are rolled back so a bad repo never leaves a half-open sandbox
		// behind.
		var err error
		wts, err = provisionWorktrees(ctx, req.ProviderID, req.Repos, sandboxDir)
		if err != nil {
			for _, w := range wts {
				if rerr := removeWorktree(w.repo, w.path, w.branch); rerr != nil {
					log.Printf("execution host: rollback %s: %v", w.path, rerr)
				}
			}
			_ = os.RemoveAll(sandboxDir)
			// The provision ctx may have expired (git worktree add on a slow
			// repo can eat the whole budget), so report the failure on a
			// fresh context: the server's provision wait resolves with the
			// real error instead of its own timeout.
			errCtx, errCancel := context.WithTimeout(context.Background(), 5*time.Second)
			_ = p.c.PostHostProviderError(errCtx, p.hostID, req.ProviderID, err.Error())
			errCancel()
			return nil
		}
		for _, w := range wts {
			extraRoots = append(extraRoots, w.path)
		}
	} else {
		// No repos: an empty sandbox. Create the container so the session has
		// an isolated, writable working directory.
		if err := os.MkdirAll(sandboxDir, 0o755); err != nil {
			_ = p.c.PostHostProviderError(ctx, p.hostID, req.ProviderID, err.Error())
			return nil
		}
	}
	// Track the sandbox before serving it so a release request (or an error
	// below) can stop the serve loop and remove the directory.
	sctx, scancel := context.WithCancel(context.Background())
	p.mu.Lock()
	p.serves[req.ProviderID] = &serveState{cancel: scancel, dir: sandboxDir, worktrees: wts}
	p.mu.Unlock()

	// DiscoverRoots lists files from the container and every worktree (each
	// bounded by its own file budget) and finds skills across every worktree
	// too, so a repo's skills load wherever it sits in the sandbox. An empty
	// sandbox lists no files.
	env, err := exec.DiscoverRoots(sandboxDir, extraRoots)
	if err != nil {
		p.release(api.HostRequest{ProviderID: req.ProviderID})
		_ = p.c.PostHostProviderError(ctx, p.hostID, req.ProviderID, err.Error())
		return nil
	}
	env.ID = req.ProviderID
	env.Name = p.hostID
	env.MCPServers = hubSummary(p.mcp, p.hostID)

	// Register the sandbox's environment with the session, then open the
	// session's exec connection in a goroutine: registering makes the provider
	// active and resolves the server's provision wait. ServeExec retries on
	// drops, so a brief network blip reconnects the provider without
	// re-provisioning. Sandboxed providers serve under a cancellable context
	// so a release request can stop them and remove the directory.
	if err := p.c.PostExecContext(ctx, req.SessionID, env); err != nil {
		p.release(api.HostRequest{ProviderID: req.ProviderID})
		_ = p.c.PostHostProviderError(ctx, p.hostID, req.ProviderID, err.Error())
		return nil
	}
	disp := tools.NewDispatcherWithSkills(env.Skills)
	go p.serve(sctx, req.SessionID, req.ProviderID, disp, env, sandboxDir)
	return nil
}

// release tears down a sandbox the host created for a session: it stops the
// sandbox's serve loop, removes every worktree (and its branch), prunes each
// repo's worktree admin entries, and removes the container directory. It is
// idempotent — an unknown provider id (a duplicate release, or a release for a
// provision that already failed and cleaned up) is a no-op — so a stale
// release from a reconnecting server is harmless.
func (p *provisioner) release(req api.HostRequest) {
	p.mu.Lock()
	st, ok := p.serves[req.ProviderID]
	if ok {
		delete(p.serves, req.ProviderID)
	}
	p.mu.Unlock()
	if !ok {
		return
	}
	if st.cancel != nil {
		st.cancel()
	}
	pruned := map[string]bool{}
	for _, w := range st.worktrees {
		if err := removeWorktree(w.repo, w.path, w.branch); err != nil {
			log.Printf("execution host: release %s: %v", req.ProviderID, err)
		}
		pruned[w.repo] = true
	}
	if st.dir != "" {
		_ = os.RemoveAll(st.dir)
	}
	for repo := range pruned {
		pruneRepoWorktrees(repo)
	}
}

// serve holds a session's exec connection open, running every tool call in
// the sandbox directory and streaming the output back. It lives until ctx is
// cancelled (a release request for the sandbox); on a dropped connection it
// retries, so the provider re-registers on reconnect (e.g. after a server
// restart) without re-provisioning. env is the sandbox's reported environment:
// it is re-posted before each (re)connect because a server restart wipes the
// pending-context slot, and without it the re-registered provider would lose
// the system/files/skills message it reports to the model.
func (p *provisioner) serve(ctx context.Context, sessionID, providerID string, disp *tools.Dispatcher, env api.ExecContext, dir string) {
	for {
		if err := p.c.PostExecContextIfStale(ctx, sessionID, env); err != nil && ctx.Err() == nil {
			log.Printf("execution host: sandbox %s: re-post context: %v", providerID, err)
		}
		err := p.c.ServeExec(ctx, sessionID, func(ctx context.Context, name string, args []byte) (io.ReadCloser, error) {
			// MCP servers hosted on this machine (e.g. behind a VPN) are
			// served here: the porter server routes CallMCP for a host-owned
			// server down this exec channel, and the local hub runs the call
			// against the server. Everything else goes to the dispatcher.
			if name == mcp.CallTool {
				return p.mcp.Run(ctx, mcp.CallTool, args)
			}
			return disp.RunDir(ctx, name, args, dir)
		}, client.ExecConn{ID: providerID, Name: p.hostID, Kind: "host"})
		if ctx.Err() != nil {
			return
		}
		// Name why the stream ended: without this line a broken exec stream
		// (a scan failure, a proxy cut) leaves no trace on the host, and the
		// reconnect a second later looks routine.
		if err != nil {
			log.Printf("execution host: sandbox %s: exec stream: %v", providerID, err)
		}
		time.Sleep(time.Second)
	}
}

// offer lists the sandbox folders found on disk (minus the ones already being
// served) and asks the server which still belong to live chats. Kept folders
// are reconnected to their chats first, so chats come back before any cleanup
// starts; refused folders are cleaned up after, one at a time. It is called on
// every (re)connect and is idempotent, so a reconnect storm or a server restart
// that wiped the offer's answer just re-offers. If the server cannot answer
// (down, or this host id not registered), every folder is kept: nothing is
// deleted on a guess.
func (p *provisioner) offer(ctx context.Context) {
	p.offerMu.Lock()
	defer p.offerMu.Unlock()
	started := time.Now()
	entries, err := os.ReadDir(p.worktrees)
	if err != nil {
		log.Printf("execution host: offer: no sandbox root yet (%v)", err)
		return
	}
	var providers []string
	p.mu.Lock()
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		if _, serving := p.serves[e.Name()]; serving {
			continue
		}
		providers = append(providers, e.Name())
	}
	p.mu.Unlock()
	if len(providers) == 0 {
		return
	}
	log.Printf("execution host: offer: %d sandbox folder(s) on disk", len(providers))
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	verdicts, err := p.c.OfferSandboxes(ctx, p.hostID, providers)
	if err != nil {
		log.Printf("execution host: offer failed (%v); keeping all sandboxes", err)
		return
	}
	var kept []api.SandboxVerdict
	var refused []string
	for _, v := range verdicts {
		if v.Keep && v.SessionID == "" {
			log.Printf("execution host: offer: keep %s without a session id; refusing to attach", v.ProviderID)
			continue
		}
		if v.Keep {
			kept = append(kept, v)
			continue
		}
		refused = append(refused, v.ProviderID)
	}
	log.Printf("execution host: offer: %d kept, %d refused (server answered in %s)",
		len(kept), len(refused), time.Since(started).Round(time.Millisecond))
	// Reconnect every kept sandbox before any delete starts: a refused folder's
	// delete runs git worktree remove, which can take a while, and a kept folder
	// after it would wait for it.
	attached := p.attachKept(kept)
	// Delete the refused folders after the reconnects, one at a time: two
	// folders from the same repo must not run git worktree prune at once.
	for _, providerID := range refused {
		p.gc(providerID)
	}
	log.Printf("execution host: offer: done in %s (%d reconnected, %d refused folders handled)",
		time.Since(started).Round(time.Millisecond), attached, len(refused))
}

// attachLimit is the most kept sandboxes that reconnect at once. Each attach
// posts a context over the network, so a few in parallel cut startup time
// without flooding the server.
const attachLimit = 4

// attachKept reconnects every kept sandbox to its chat, up to attachLimit at a
// time, and returns how many reconnected.
func (p *provisioner) attachKept(kept []api.SandboxVerdict) int {
	var mu sync.Mutex
	attached := 0
	var wg sync.WaitGroup
	sem := make(chan struct{}, attachLimit)
	for _, v := range kept {
		wg.Add(1)
		go func(v api.SandboxVerdict) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			if err := p.attach(v.SessionID, v.ProviderID); err != nil {
				log.Printf("execution host: reconnect sandbox %s: %v", v.ProviderID, err)
				return
			}
			mu.Lock()
			attached++
			mu.Unlock()
		}(v)
	}
	wg.Wait()
	return attached
}

// attach reconnects an existing sandbox folder to the chat it belongs to: it
// is provision's twin for a sandbox that already exists on disk (created by a
// previous host run, adopted through the offer/accept handshake). The folder
// is the source of truth for what the sandbox holds — its worktrees are
// re-scanned so a later release can tear them down — and once serving, the
// chat resumes automatically (RegisterExec activates the provider). Idempotent:
// a folder already being served is a no-op.
func (p *provisioner) attach(sessionID, providerID string) error {
	started := time.Now()
	dir := filepath.Join(p.worktrees, providerID)
	p.mu.Lock()
	if _, ok := p.serves[providerID]; ok {
		p.mu.Unlock()
		return nil // already serving
	}
	p.mu.Unlock()
	if fi, err := os.Stat(dir); err != nil || !fi.IsDir() {
		// The row says this chat has a sandbox here, but the folder is gone
		// (deleted by hand, or this machine never had it). The chat stays
		// paused; do not recreate or delete anything.
		return fmt.Errorf("sandbox folder %s not found on this host", providerID)
	}
	// Re-discover the worktrees the folder holds (mirroring cleanup's scan) so
	// the serve state carries them and a later release tears them down.
	var wts []worktreeRef
	var extraRoots []string
	subs, err := os.ReadDir(dir)
	if err == nil {
		for _, sub := range subs {
			if !sub.IsDir() {
				continue
			}
			sp := filepath.Join(dir, sub.Name())
			if repo := repoOfWorktree(sp); repo != "" {
				wts = append(wts, worktreeRef{repo: repo, path: sp, branch: worktreeBranch(sp)})
				extraRoots = append(extraRoots, sp)
			}
		}
	}
	env, err := exec.DiscoverRoots(dir, extraRoots)
	if err != nil {
		return fmt.Errorf("discover adopted sandbox: %w", err)
	}
	env.ID = providerID
	env.Name = p.hostID
	env.MCPServers = hubSummary(p.mcp, p.hostID)

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	// Register the sandbox before serving it, so a release request arriving
	// between now and the first ServeExec can stop it. The folder is never
	// deleted here — an attach failure leaves the folder for a later offer.
	sctx, scancel := context.WithCancel(context.Background())
	p.mu.Lock()
	p.serves[providerID] = &serveState{cancel: scancel, dir: dir, worktrees: wts}
	p.mu.Unlock()
	if err := p.c.PostExecContextIfStale(ctx, sessionID, env); err != nil {
		scancel()
		p.mu.Lock()
		delete(p.serves, providerID)
		p.mu.Unlock()
		return fmt.Errorf("register context: %w", err)
	}
	disp := tools.NewDispatcherWithSkills(env.Skills)
	go p.serve(sctx, sessionID, providerID, disp, env, dir)
	log.Printf("execution host: reconnected session %s to sandbox %s in %s",
		sessionID, providerID, time.Since(started).Round(time.Millisecond))
	return nil
}

// gc deletes a sandbox folder the server refused. Worktree folders are
// deleted even when dirty, but their branches are kept (and logged): the
// branch is the chat's committed file history, and an unattended cleanup must
// never destroy it — the folder is just a checkout. Empty (no-repo) sandboxes
// hold nothing, so they are simply removed. Only folders the server refused
// are ever touched, and a folder being served is never refused (offer skips
// it), so this cannot delete a live sandbox.
func (p *provisioner) gc(providerID string) {
	started := time.Now()
	dir := filepath.Join(p.worktrees, providerID)
	p.mu.Lock()
	if _, serving := p.serves[providerID]; serving {
		p.mu.Unlock()
		return
	}
	p.mu.Unlock()
	if _, err := os.Stat(dir); err != nil {
		return // already gone
	}
	log.Printf("execution host: removing refused sandbox %s", providerID)
	for repo := range removeSandboxEntry(dir, true) {
		pruneRepoWorktrees(repo)
	}
	log.Printf("execution host: removed refused sandbox %s in %s",
		providerID, time.Since(started).Round(time.Millisecond))
}

// hubSummary renders a hub's servers as reported metadata, tagged with the
// host id so the server-side hub can show where each server lives.
func hubSummary(h *mcp.Hub, hostID string) []api.MCPServer {
	out := h.Summary()
	for i := range out {
		out[i].Host = hostID
	}
	return out
}

// randSuffix returns 4 bytes of crypto randomness as hex, for the per-process
// host instance id. A failure is vanishingly unlikely; an empty suffix still
// leaves host id + pid unique among live processes.
func randSuffix() string {
	var b [4]byte
	if _, err := rand.Read(b[:]); err != nil {
		return ""
	}
	return fmt.Sprintf("%x", b)
}

// lockHost acquires the per-host lock for hostID and returns a function that
// releases it. The lock is a flock on ~/.porter/<hostID>/pid.lock (the
// directory is created if needed), held for the process lifetime; flock
// releases automatically on process exit, even a hard kill, so no stale-lock
// cleanup is ever needed. Every host locks its own id's file, so only
// duplicates of the same id contend — which is what a second agent on one
// machine claiming that id would be.
func lockHost(hostID string) (func(), error) {
	path := filepath.Join(hostDir(hostID), "pid.lock")
	unlock, err := lockHostAt(path)
	if err != nil {
		return nil, fmt.Errorf("another execution host is already running as %q (lock %s is held); stop it, or set PORTER_HOST_ID to a different id to run another host on this machine", hostID, path)
	}
	return unlock, nil
}

// lockHostAt is the shared lock primitive with an explicit lock path, so
// tests can lock a temp file. It opens the path, takes a non-blocking
// exclusive flock, and returns an unlock func that closes the file (releasing
// the lock). A second lock on the same path while the first is held fails.
func lockHostAt(path string) (func(), error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return nil, fmt.Errorf("host lock: create %s: %w", filepath.Dir(path), err)
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, fmt.Errorf("host lock: open %s: %w", path, err)
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("host lock: another process already holds %s; stop it before starting another host", path)
	}
	// Write our pid so the lock file doubles as a record of who holds it.
	_, _ = fmt.Fprintf(f, "%d\n", os.Getpid())
	return func() { _ = f.Close() }, nil
}
