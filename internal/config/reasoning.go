package config

import (
	"fmt"
	"strings"
)

// ReasoningEffortEnv is the environment variable that sets how much thinking
// the model may spend on a request. See ParseReasoningEffort.
const ReasoningEffortEnv = "PORTER_REASONING_EFFORT"

// reasoningEfforts lists the gateway's reasoning.effort values, from the least
// thinking to the most. "none" turns reasoning off.
var reasoningEfforts = []string{"none", "minimal", "low", "medium", "high", "xhigh", "max"}

// ParseReasoningEffort reads the value of PORTER_REASONING_EFFORT. An empty
// value means no setting: the request carries no `reasoning` object, so the
// gateway or the model picks its own default. Any other value must be one of
// reasoningEfforts, so a typo stops the server at startup instead of sending
// requests with a setting the gateway ignores.
func ParseReasoningEffort(value string) (string, error) {
	value = strings.ToLower(strings.TrimSpace(value))
	if value == "" {
		return "", nil
	}
	for _, effort := range reasoningEfforts {
		if value == effort {
			return value, nil
		}
	}
	return "", fmt.Errorf("%s: %q is not one of %s", ReasoningEffortEnv, value, strings.Join(reasoningEfforts, ", "))
}
