package config

import "testing"

func TestParseReasoningEffort(t *testing.T) {
	tests := []struct {
		value string
		want  string
		ok    bool
	}{
		{"", "", true},
		{"high", "high", true},
		{"none", "none", true},
		{" MAX ", "max", true},
		{"hihg", "", false},
	}
	for _, tt := range tests {
		got, err := ParseReasoningEffort(tt.value)
		if (err == nil) != tt.ok {
			t.Errorf("ParseReasoningEffort(%q) error = %v, want ok=%v", tt.value, err, tt.ok)
			continue
		}
		if got != tt.want {
			t.Errorf("ParseReasoningEffort(%q) = %q, want %q", tt.value, got, tt.want)
		}
	}
}

func TestEnvReadsReasoningEffort(t *testing.T) {
	t.Setenv("PORTER_REASONING_EFFORT", "high")
	if got := Env().ReasoningEffort; got != "high" {
		t.Fatalf("Env().ReasoningEffort = %q, want high", got)
	}
}

func TestValidateRejectsBadReasoningEffort(t *testing.T) {
	t.Setenv("PORTER_BASE_URL", "http://example/v1")
	t.Setenv("PORTER_MODEL", "m")
	t.Setenv("PORTER_REASONING_EFFORT", "hihg")
	if err := Env().Validate(); err == nil {
		t.Fatal("Validate accepted a bad PORTER_REASONING_EFFORT value")
	}
}

func TestValidateAcceptsUnsetReasoningEffort(t *testing.T) {
	t.Setenv("PORTER_BASE_URL", "http://example/v1")
	t.Setenv("PORTER_MODEL", "m")
	t.Setenv("PORTER_REASONING_EFFORT", "")
	cfg := Env()
	if cfg.ReasoningEffort != "" {
		t.Fatalf("Env().ReasoningEffort = %q, want empty", cfg.ReasoningEffort)
	}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("Validate() error = %v, want nil", err)
	}
}
