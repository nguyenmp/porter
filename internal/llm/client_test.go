package llm

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"porter/internal/config"
)

// TestStreamRequestsUsage ensures the streaming request asks the provider for
// token usage via stream_options.include_usage. OpenAI-compatible providers
// (and LiteLLM in front of them) omit `usage` from a streamed response unless
// this flag is set, so without it turn metadata can never report input/output
// token counts.
func TestStreamRequestsUsage(t *testing.T) {
	var got []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: [DONE]\n")
	}))
	defer srv.Close()

	client := NewClient(config.Config{BaseURL: srv.URL + "/v1", Model: "m"}, nil)
	body, err := client.Stream(t.Context(), []ChatMessage{UserMessage("hi")}, nil)
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	body.Close()

	var req struct {
		StreamOptions *struct {
			IncludeUsage bool `json:"include_usage"`
		} `json:"stream_options"`
	}
	if err := json.Unmarshal(got, &req); err != nil {
		t.Fatalf("unmarshal request body %q: %v", got, err)
	}
	if req.StreamOptions == nil || !req.StreamOptions.IncludeUsage {
		t.Fatalf("request body missing stream_options.include_usage=true; got: %s", got)
	}
}

// TestStreamSendsProvider checks the configured provider preference arrives in
// the request as the `provider` object, because that is what pins the endpoint
// that answers.
func TestStreamSendsProvider(t *testing.T) {
	prefs, err := config.ParseProvider("deepinfra/fp8")
	if err != nil {
		t.Fatalf("ParseProvider: %v", err)
	}
	body := streamBody(t, config.Config{BaseURL: "unused", Model: "m", Provider: prefs})

	var req struct {
		Provider *struct {
			Only           []string `json:"only"`
			AllowFallbacks *bool    `json:"allow_fallbacks"`
		} `json:"provider"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatalf("unmarshal request body %q: %v", body, err)
	}
	if req.Provider == nil {
		t.Fatalf("request body has no provider object; got: %s", body)
	}
	if len(req.Provider.Only) != 1 || req.Provider.Only[0] != "deepinfra/fp8" {
		t.Fatalf("provider.only = %v, want [deepinfra/fp8]", req.Provider.Only)
	}
	if req.Provider.AllowFallbacks == nil || *req.Provider.AllowFallbacks {
		t.Fatalf("provider.allow_fallbacks = %v, want false", req.Provider.AllowFallbacks)
	}
}

// TestStreamOmitsProvider keeps the default request unchanged: with no
// preference set, the request carries no provider object and the gateway
// routes as it did before.
func TestStreamOmitsProvider(t *testing.T) {
	body := streamBody(t, config.Config{BaseURL: "unused", Model: "m"})
	if bytes.Contains(body, []byte(`"provider"`)) {
		t.Fatalf("request body mentions a provider object when none is set: %s", body)
	}
}

// TestStreamSendsReasoningEffort checks the configured effort arrives as
// reasoning.effort, because that is what says how much thinking the provider
// may spend.
func TestStreamSendsReasoningEffort(t *testing.T) {
	body := streamBody(t, config.Config{BaseURL: "unused", Model: "m", ReasoningEffort: "high"})

	var req struct {
		Reasoning *struct {
			Effort string `json:"effort"`
		} `json:"reasoning"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatalf("unmarshal request body %q: %v", body, err)
	}
	if req.Reasoning == nil || req.Reasoning.Effort != "high" {
		t.Fatalf("reasoning = %+v, want effort high; got: %s", req.Reasoning, body)
	}
}

// TestStreamOmitsReasoningEffort keeps the default request unchanged: with the
// variable unset, the request carries no reasoning object, so the provider
// keeps its own default.
func TestStreamOmitsReasoningEffort(t *testing.T) {
	body := streamBody(t, config.Config{BaseURL: "unused", Model: "m"})
	if bytes.Contains(body, []byte(`"reasoning"`)) {
		t.Fatalf("request body mentions reasoning when the effort is unset: %s", body)
	}
}

// TestStreamSendsExtraParamsHeader checks every request tells the gateway to
// forward body fields it does not recognise. Without that header a gateway such
// as Bifrost drops the provider object, so OpenRouter never sees the pin.
func TestStreamSendsExtraParamsHeader(t *testing.T) {
	var got string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = r.Header.Get("x-bf-passthrough-extra-params")
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: [DONE]\n")
	}))
	defer srv.Close()

	client := NewClient(config.Config{BaseURL: srv.URL + "/v1", Model: "m"}, nil)
	body, err := client.Stream(t.Context(), []ChatMessage{UserMessage("hi")}, nil)
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	body.Close()

	if got != "true" {
		t.Fatalf("x-bf-passthrough-extra-params = %q, want true", got)
	}
}

// streamBody sends one request through a test server and returns the body the
// client built.
func streamBody(t *testing.T, cfg config.Config) []byte {
	t.Helper()
	var got []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: [DONE]\n")
	}))
	defer srv.Close()

	cfg.BaseURL = srv.URL + "/v1"
	client := NewClient(cfg, nil)
	body, err := client.Stream(t.Context(), []ChatMessage{UserMessage("hi")}, nil)
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	body.Close()
	return got
}
