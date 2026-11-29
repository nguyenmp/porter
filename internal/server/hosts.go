package server

import (
	"encoding/json"
	"net/http"

	"github.com/go-chi/chi/v5"

	"porter/internal/api"
)

// handleHosts returns every registered execution host (persistent agents that
// can provision execution contexts, e.g. the laptop agent), for the web UI's
// "new chat on" picker.
//
// Each host's repo list is the bulk of this response — hundreds of paths, for a
// picker that needs them only once a host is chosen — so ?repos=0 leaves it
// out, and ?id=<host> returns that one host with its repos.
func (s *Server) handleHosts(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	hosts := s.store.Hosts()
	if id := r.URL.Query().Get("id"); id != "" {
		kept := hosts[:0]
		for _, h := range hosts {
			if h.ID == id {
				kept = append(kept, h)
			}
		}
		hosts = kept
	}
	if r.URL.Query().Get("repos") == "0" {
		// Context is shared with the store, so copy it before clearing the
		// field: trimming the response must not trim the server's state.
		for i := range hosts {
			if hosts[i].Context == nil {
				continue
			}
			ctx := *hosts[i].Context
			ctx.Repos = nil
			hosts[i].Context = &ctx
		}
	}
	_ = json.NewEncoder(w).Encode(api.HostsResponse{Hosts: hosts})
}

// handleHostExec registers a client as an execution host and holds the
// connection open, pushing each provision request the server needs down it as
// NDJSON. The host's id is its URL path segment (e.g. the hostname); name and
// kind ride as query params, matching a session's exec connection. The
// deferred UnregisterHost removes exactly this registration.
func (s *Server) handleHostExec(w http.ResponseWriter, r *http.Request) {
	ch := make(chan api.HostRequest, 8)
	q := r.URL.Query()
	conn, err := s.store.RegisterHost(ch, chi.URLParam(r, "host_id"), q.Get("name"), q.Get("kind"), q.Get("instance"))
	if err != nil {
		// Another host agent owns this host id: tell the caller loudly
		// instead of letting a second agent silently shadow the first.
		http.Error(w, err.Error(), http.StatusConflict)
		return
	}
	defer s.store.UnregisterHost(conn)

	w.Header().Set("Content-Type", "application/x-ndjson")
	w.WriteHeader(http.StatusOK)
	// Flush the 200 now so the host's ServeHost sees the connection accepted
	// immediately, instead of only when the first provision request arrives
	// (an idle host could otherwise never observe its own registration).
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

// handleHostContext registers the base environment context of the connected
// execution host (system, default working directory, files, skills). The host
// agent posts it when it connects so the "new chat on" picker can show where
// a host runs and what skills it has.
func (s *Server) handleHostContext(w http.ResponseWriter, r *http.Request) {
	var ctx api.ExecContext
	if err := json.NewDecoder(r.Body).Decode(&ctx); err != nil {
		http.Error(w, "invalid host context: "+err.Error(), http.StatusBadRequest)
		return
	}
	if err := s.store.SetHostContext(ctx); err != nil {
		http.Error(w, err.Error(), http.StatusConflict)
		return
	}
	w.WriteHeader(http.StatusOK)
}

// handleHostProviderError reports that a host failed to provision a provider
// (e.g. a requested repo could not be checked out). The waiting
// session-create request gets the error; the session itself keeps its local
// fallback.
func (s *Server) handleHostProviderError(w http.ResponseWriter, r *http.Request) {
	var req api.ProviderErrorRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "invalid provider error: "+err.Error(), http.StatusBadRequest)
		return
	}
	if err := s.store.HostProviderError(chi.URLParam(r, "host_id"), chi.URLParam(r, "provider_id"), req.Error); err != nil {
		http.Error(w, err.Error(), http.StatusNotFound)
		return
	}
	w.WriteHeader(http.StatusOK)
}

// handleSandboxOffer answers an execution host's startup offer: the host posts
// the provider ids of the sandbox folders it found on disk, and the server
// says which still belong to live, unarchived chats (keep, naming the chat to
// reconnect it to) and which are dead (refuse — archived or unknown). The host
// reconnects the kept sandboxes and cleans up the refused ones, so cleanup
// only ever touches folders the server explicitly refused. An offer from a
// host id that is not connected is refused outright (409): the host should
// register before offering.
func (s *Server) handleSandboxOffer(w http.ResponseWriter, r *http.Request) {
	var req api.SandboxOfferRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "invalid offer: "+err.Error(), http.StatusBadRequest)
		return
	}
	verdicts, err := s.store.OfferSandboxes(chi.URLParam(r, "host_id"), req.Providers)
	if err != nil {
		http.Error(w, err.Error(), http.StatusConflict)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(api.SandboxOfferResponse{Verdicts: verdicts})
}
