package config

import (
	"fmt"
	"os"
)

const (
	DefaultBaseURL   = "https://api.openai.com/v1"
	DefaultModel     = "gpt-4o-mini"
	DefaultAddr      = "127.0.0.1:8787"
	DefaultServerURL = "http://127.0.0.1:8787"
)

// Config holds the settings for the server process, which owns the LLM
// connection and tool execution.
type Config struct {
	// Addr is the address the server listens on.
	Addr     string
	BaseURL  string
	Model    string
	APIKey   string
	Provider *ProviderPreferences
	// ReasoningEffort is the gateway's `reasoning.effort` value: how much
	// thinking the model may spend on a request. Empty leaves the `reasoning`
	// object off the request, so the provider keeps its own default.
	ReasoningEffort string
	// Image settings back the generate_image tool. An image model usually sits
	// on a different endpoint from the chat model, so each piece can be set on
	// its own; an unset piece falls back to the chat setting, which suits a
	// gateway that serves both behind one key. An empty ImageModel means no
	// image model is configured, and the tool says so instead of guessing.
	ImageModel   string
	ImageBaseURL string
	ImageAPIKey  string
	// providerErr holds a bad PORTER_PROVIDER value. Env records it and
	// Validate reports it, so a misspelled routing field stops the server at
	// startup rather than sending requests somewhere you did not intend.
	providerErr error
	// reasoningErr holds a bad PORTER_REASONING_EFFORT value, for the same
	// reason: a typo stops the server instead of reaching the gateway.
	reasoningErr error
}

// Env reads server configuration from environment variables. It does not
// validate; callers should validate before use.
func Env() Config {
	provider, providerErr := ParseProvider(os.Getenv(ProviderEnv))
	reasoningEffort, reasoningErr := ParseReasoningEffort(os.Getenv(ReasoningEffortEnv))
	return Config{
		Addr:            getenv("PORTER_ADDR", DefaultAddr),
		BaseURL:         getenv("PORTER_BASE_URL", DefaultBaseURL),
		Model:           getenv("PORTER_MODEL", DefaultModel),
		APIKey:          os.Getenv("PORTER_API_KEY"),
		Provider:        provider,
		ReasoningEffort: reasoningEffort,
		providerErr:     providerErr,
		reasoningErr:    reasoningErr,
		ImageModel:      os.Getenv("PORTER_IMAGE_MODEL"),
		ImageBaseURL:    os.Getenv("PORTER_IMAGE_BASE_URL"),
		ImageAPIKey:     os.Getenv("PORTER_IMAGE_API_KEY"),
	}
}

// Image returns the image generation settings, filling each unset piece from
// the chat settings. ok is false when no image model is configured, which
// disables the generate_image tool.
func (c Config) Image() (model, baseURL, apiKey string, ok bool) {
	if c.ImageModel == "" {
		return "", "", "", false
	}
	baseURL = c.ImageBaseURL
	if baseURL == "" {
		baseURL = c.BaseURL
	}
	apiKey = c.ImageAPIKey
	if apiKey == "" {
		apiKey = c.APIKey
	}
	return c.ImageModel, baseURL, apiKey, true
}

// Validate checks that required fields are present and meaningful.
func (c Config) Validate() error {
	if c.BaseURL == "" {
		return fmt.Errorf("base URL is required (set PORTER_BASE_URL)")
	}
	if c.Model == "" {
		return fmt.Errorf("model is required (set PORTER_MODEL)")
	}
	if c.APIKey == "" && c.BaseURL == DefaultBaseURL {
		return fmt.Errorf("API key is required for the default endpoint (set PORTER_API_KEY)")
	}
	if c.providerErr != nil {
		return c.providerErr
	}
	if c.reasoningErr != nil {
		return c.reasoningErr
	}
	// An image model on the default endpoint needs a key of its own, so a
	// misconfiguration stops the server at startup instead of at the first
	// generate_image call.
	if _, baseURL, apiKey, ok := c.Image(); ok && apiKey == "" && baseURL == DefaultBaseURL {
		return fmt.Errorf("API key is required for the default image endpoint (set PORTER_IMAGE_API_KEY)")
	}
	return nil
}

// ClientConfig holds the settings for a thin client (REPL or one-shot) that
// talks to the server over HTTP and owns no conversation state.
type ClientConfig struct {
	// ServerURL is the base URL of the porter server.
	ServerURL string
	// LogFile, when set, sends the event stream and progress lines to this file
	// instead of stderr, to keep the REPL terminal quiet (e.g. inside a
	// container).
	LogFile string
	// Username/Password, when set, are sent as HTTP Basic Auth on every request
	// so a reverse proxy (e.g. Caddy basic_auth) can authenticate the client.
	Username string
	Password string
	// Session, when set, resumes this existing session (a session id) instead
	// of creating a new one: the REPL and one-shot CLI replay its history and
	// append new turns to it.
	Session string
}

// ClientEnv reads client configuration from environment variables.
func ClientEnv() ClientConfig {
	return ClientConfig{
		ServerURL: getenv("PORTER_SERVER_URL", DefaultServerURL),
		LogFile:   os.Getenv("PORTER_LOG"),
		Username:  os.Getenv("PORTER_AUTH_USERNAME"),
		Password:  os.Getenv("PORTER_AUTH_PASSWORD"),
		Session:   os.Getenv("PORTER_SESSION"),
	}
}

func getenv(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}
