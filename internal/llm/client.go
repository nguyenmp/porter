package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"porter/internal/config"
)

// chatRequest is the subset of the Chat Completions request body we send.
// Messages are pre-encoded (see wireMessages) because a message carrying
// images has to be rewritten into content parts on the way out, and pre-encoded
// messages let that rewrite touch only the messages that need it.
type chatRequest struct {
	Model    string            `json:"model"`
	Messages []json.RawMessage `json:"messages"`
	Tools    []Tool            `json:"tools,omitempty"`
	Stream   bool              `json:"stream"`
	// StreamOptions requests the provider's token usage on the final streamed
	// chunk. OpenAI-compatible providers (and LiteLLM in front of them) omit
	// `usage` from a streaming response unless include_usage is set, so without
	// it turn metadata can never report input/output token counts.
	StreamOptions *streamOptions `json:"stream_options,omitempty"`
	// Reasoning asks the provider for chain-of-thought output. It is the
	// gateway's reasoning control: `effort` says how much thinking to spend.
	// OpenRouter reads this object and turns it into whatever the upstream
	// provider wants; a model that cannot reason ignores it instead of
	// failing the request. It comes from PORTER_REASONING_EFFORT, and stays
	// nil when that variable is unset, so the provider keeps its own default.
	Reasoning *reasoningConfig `json:"reasoning,omitempty"`
	// Provider, when set, is the gateway's routing object: which endpoints may
	// answer this request. Left out when unset, so the gateway keeps its own
	// default.
	Provider *config.ProviderPreferences `json:"provider,omitempty"`
}

// streamOptions is the Chat Completions stream_options payload. IncludeUsage
// asks the provider to send a final chunk carrying the round-trip token usage.
type streamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

// reasoningConfig is the `reasoning` object of a Chat Completions request.
// Effort is the OpenRouter scale: "max", "xhigh", "high", "medium", "low",
// "minimal", or "none". OpenRouter translates it for models that want a token
// budget instead, and ignores it for models that cannot reason.
type reasoningConfig struct {
	Effort string `json:"effort,omitempty"`
}

// Client makes streaming Chat Completions requests.
type Client struct {
	cfg    config.Config
	http   *http.Client
	closer io.Closer

	// Debug, when non-nil, receives progress lines (connect, upload, first
	// byte) on a writer such as stderr. Leave nil to keep output quiet.
	Debug io.Writer

	// ResolveImage turns an image location stored on a message — a hosted asset
	// URL — into the data URL the provider needs, since the provider cannot
	// reach the porter server. A message whose image is already a data URL
	// needs no resolver, so this can stay nil until images become assets.
	ResolveImage ResolveImage
}

// NewClient returns a Client for the given configuration.
func NewClient(cfg config.Config, hc *http.Client) *Client {
	if hc == nil {
		hc = http.DefaultClient
	}
	return &Client{cfg: cfg, http: hc}
}

// debugf writes a formatted progress line to Debug, if set.
func (c *Client) debugf(format string, args ...any) {
	if c.Debug == nil {
		return
	}
	fmt.Fprintf(c.Debug, "porter: "+format+"\n", args...)
}

// After returns the underlying HTTP connection for closing after streaming.
func (c *Client) After() io.Closer {
	return c.closer
}

// Stream starts a streaming Chat Completions request for the given messages
// and returns the raw SSE response body. Strip the base URL's trailing slash
// so the endpoint join is predictable. When tools is non-empty it is declared
// to the model so it may respond with tool calls.
func (c *Client) Stream(ctx context.Context, messages []ChatMessage, tools []Tool) (io.ReadCloser, error) {
	wire, err := wireMessages(messages, c.ResolveImage)
	if err != nil {
		return nil, fmt.Errorf("encode messages: %w", err)
	}
	chatReq := chatRequest{
		Model:         c.cfg.Model,
		Messages:      wire,
		Tools:         tools,
		Stream:        true,
		StreamOptions: &streamOptions{IncludeUsage: true},
		Provider:      c.cfg.Provider,
	}
	// No effort set means no `reasoning` object on the wire, so the gateway or
	// the model keeps its own default.
	if c.cfg.ReasoningEffort != "" {
		chatReq.Reasoning = &reasoningConfig{Effort: c.cfg.ReasoningEffort}
	}
	body, err := json.Marshal(chatReq)
	if err != nil {
		return nil, fmt.Errorf("marshal request: %w", err)
	}

	endpoint := strings.TrimSuffix(c.cfg.BaseURL, "/") + "/chat/completions"
	c.debugf("uploading %d byte prompt to %s (model=%s)", len(body), endpoint, c.cfg.Model)
	if HasImages(messages) {
		// A request that carries an image holds megabytes of base64 inline;
		// printing it would bury the rest of the log, so only the size is
		// reported.
		c.debugf("payload omitted (%d bytes): the request carries an attached image", len(body))
	} else {
		c.debugf("payload: %s", body)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	if c.cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.cfg.APIKey)
	}
	// A gateway such as Bifrost drops request-body fields it does not recognise —
	// the provider routing object among them — unless this header tells it to
	// pass them through. The header does nothing when the body carries no such
	// field, so it goes on every request rather than being tied to Provider.
	req.Header.Set("x-bf-passthrough-extra-params", "true")

	c.debugf("connecting to %s...", endpoint)
	start := time.Now()
	resp, err := c.http.Do(req)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", endpoint, err)
	}
	c.debugf("connected in %s: status=%s content-type=%s", time.Since(start).Round(time.Millisecond), resp.Status, resp.Header.Get("Content-Type"))

	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		resp.Body.Close()
		return nil, fmt.Errorf("%s: unexpected status %s: %s", endpoint, resp.Status, strings.TrimSpace(string(msg)))
	}
	c.closer = resp.Body
	return resp.Body, nil
}
