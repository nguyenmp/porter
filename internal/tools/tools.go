// Package tools defines the tools an agent may call and the providers that
// execute them: `shell` (running a command in the working directory, the
// escape hatch), the file editing tools (`read_with_line_numbers`,
// `line_insert`, `line_replace`, `string_replace`), and `load_skill` (loading
// a discovered skill's full body). The dedicated tools exist to be preferred
// over shell for their own jobs; each error path points back to shell for
// what it cannot do. Tool execution is a stream so it can happen here, on a
// connected client, or on a remote host without changing the agent loop.
package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"
	"sync"

	"porter/internal/api"
	"porter/internal/handoff"
	"porter/internal/historysearch"
	"porter/internal/humanize"
	"porter/internal/llm"
	"porter/internal/projectdoc"
	"porter/internal/remoteedit"
)

// LoadSkillTool is the provider-side name of the load_skill tool. Spooling
// (internal/spool) names it when deciding which outputs deserve a spool hint.
const LoadSkillTool = "load_skill"

// shellDef is the model-facing definition of the shell tool.
func shellDef() llm.Tool {
	return llm.Tool{
		Type: "function",
		Function: llm.Function{
			Name: "shell",
			Description: "Run a shell command in the working directory and return its output. Each call is a fresh sh -c, so nothing " +
				"carries over to the next call. Use it for anything the dedicated tools do not cover: run programs and CLIs, git, " +
				"and create files. To read or change text in an existing file, prefer the file tools: read_with_line_numbers, " +
				"line_insert, line_replace, string_replace. To fetch a URL, prefer web_fetch; use curl when you need methods, " +
				"headers, auth, or downloads.\n\n" +
				"You get the output when the process you started exits. A process you leave running in the background keeps " +
				"going, but anything it prints after the call ends is lost, because porter writes the output to a temporary " +
				"file and deletes it right away.\n\n" +
				"To background a long job, start it in a call that returns at once, and send its output and exit code to real " +
				"files: nohup sh -c './server; echo $? > /tmp/server.status' > /tmp/server.log 2>&1 & echo $! > " +
				"/tmp/server.pid. Then check the job from a later call with kill -0 \"$(cat /tmp/server.pid)\" and tail " +
				"/tmp/server.log. Don't use wait: the shell in a later call did not start that process, and 'timeout 30s wait " +
				"<pid>' can't work at all, because wait is a shell builtin that timeout cannot execute.\n\n" +
				"Output streams to the caller as it lands, though the result comes back to you only when the process " +
				"exits or the timeout fires. So print progress while you wait: a silent wait loop looks hung to the " +
				"person watching, and the lines are what show you afterwards how far the job got. One short line every " +
				"ten seconds or so ('waiting 30s') is enough. Printing more often buries the output you want.\n\n" +
				"To wait for the job with a time limit and report progress, run timeout 30s sh -c 'start=$(date +%s); " +
				"while kill -0 \"$1\" 2>/dev/null; do echo \"waiting $(($(date +%s)-start))s\"; sleep 10; done' _ " +
				"\"$(cat /tmp/server.pid)\". Exit code 124 means it is still running.\n\n" +
				"Cancelling a call kills every process the call started, so start long jobs in a short call that returns " +
				"right away.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"command": map[string]any{
						"type":        "string",
						"description": "The shell command to run, e.g. 'cat main.go' or 'git diff'.",
					},
				},
				"required": []string{"command"},
			},
		},
	}
}

// loadSkillDef is the model-facing definition of the load_skill tool. Its
// description carries the metadata for every discovered skill (deduplicated),
// so the model sees what is available without loading anything.
func loadSkillDef(skills []api.Skill) llm.Tool {
	var b strings.Builder
	b.WriteString("Load the full content of a skill. Available skills:\n")
	for _, s := range skills {
		fmt.Fprintf(&b, "- %s: %s\n", s.Name, s.Description)
	}
	return llm.Tool{
		Type: "function",
		Function: llm.Function{
			Name:        "load_skill",
			Description: b.String(),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"name": map[string]any{
						"type":        "string",
						"description": "The name of the skill to load.",
					},
				},
				"required": []string{"name"},
			},
		},
	}
}

// Defs returns the base tool schemas an agent may call (shell only). It is
// what a provider with no discovered skills declares.
func Defs() []llm.Tool {
	return DefsForSkills(nil)
}

// DefsForSkills returns the tool schemas for a provider that can load the
// given skills: the base set (shell, the file editing tools, and the
// plain-language checker), plus load_skill when at least one skill is known.
func DefsForSkills(skills []api.Skill) []llm.Tool {
	// shell plus the file editing tools and the plain-language checker are the
	// base set every execution environment can serve; load_skill joins them
	// when skills are known.
	out := []llm.Tool{shellDef()}
	out = append(out, fileToolDefs()...)
	out = append(out, checkPlainLanguageDef())
	if len(skills) > 0 {
		out = append(out, loadSkillDef(skills))
	}
	return out
}

// Provider runs the tools an agent uses. It declares the tool schemas the model
// sees, executes the calls the model requests, and reports the environment it
// runs in so the agent can inject it into the model's context. Run returns a
// stream of the tool's output (combined stdout/stderr plus a trailing
// exit-status line); the agent reads it to completion. The agent depends on
// this interface, not a concrete implementation, so execution can live on the
// server, a connected client, or a remote host without changing the agent.
type Provider interface {
	// Defs returns the tools an agent may call.
	Defs() []llm.Tool

	// Run executes the named tool with raw JSON arguments and returns a stream
	// of its output. It returns an error only if the tool cannot be started;
	// command failures surface in the stream.
	Run(ctx context.Context, name string, args []byte) (io.ReadCloser, error)

	// Environment returns the execution environment context to inject into the
	// model's prompt as a system message (system, working directory, files,
	// skills), or "" when the provider has none to report. It is read fresh per
	// request so a provider swap is reflected immediately.
	Environment() string
}

// Dispatcher runs tools locally, on the process that calls it. It can be given
// the discovered skills so it can serve load_skill calls by reading each
// skill's SKILL.md; with no skills it exposes only shell.
type Dispatcher struct {
	mu     sync.RWMutex
	skills map[string]api.Skill

	// docsSeen holds the project instruction files already appended to a tool
	// result, so a session reads each one once however many files it opens in
	// that repo. One dispatcher serves one session (the local provider and each
	// execution host build theirs per session), so the map lives as long as the
	// session's context does.
	docsMu   sync.Mutex
	docsSeen map[string]bool
}

// NewDispatcher returns a dispatcher with no skills (shell only).
func NewDispatcher() *Dispatcher {
	return &Dispatcher{}
}

// NewDispatcherWithSkills returns a dispatcher that can load the given skills
// (and therefore exposes the load_skill tool).
func NewDispatcherWithSkills(skills []api.Skill) *Dispatcher {
	d := NewDispatcher()
	d.SetSkills(skills)
	return d
}

// SetSkills replaces the skills the dispatcher can load.
func (d *Dispatcher) SetSkills(skills []api.Skill) {
	m := make(map[string]api.Skill, len(skills))
	for _, s := range skills {
		m[s.Name] = s
	}
	d.mu.Lock()
	d.skills = m
	d.mu.Unlock()
}

// Skills returns the dispatcher's skills, ordered by name.
func (d *Dispatcher) Skills() []api.Skill {
	d.mu.RLock()
	out := make([]api.Skill, 0, len(d.skills))
	for _, s := range d.skills {
		out = append(out, s)
	}
	d.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

// Defs returns the tool schemas a Dispatcher can execute.
func (d *Dispatcher) Defs() []llm.Tool {
	return DefsForSkills(d.Skills())
}

// Environment returns the dispatcher's execution environment context. A local
// dispatcher reports none: it runs on the process's own machine, and discovery
// is the connected client's job.
func (d *Dispatcher) Environment() string {
	return ""
}

// Run executes the named tool, streaming its output.
func (d *Dispatcher) Run(ctx context.Context, name string, args []byte) (io.ReadCloser, error) {
	return d.RunDir(ctx, name, args, "")
}

// RunDir is Run with an explicit working directory, used by execution hosts
// that run tools inside a provisioned sandbox (each session's environment on
// the host has its own directory). An empty dir runs in the process's working
// directory, like Run.
func (d *Dispatcher) RunDir(ctx context.Context, name string, args []byte, dir string) (io.ReadCloser, error) {
	out, err := d.run(ctx, name, args, dir)
	if err != nil {
		return nil, err
	}
	return d.withProjectDocs(name, args, dir, out), nil
}

// run executes the named tool and returns its output unchanged.
func (d *Dispatcher) run(ctx context.Context, name string, args []byte, dir string) (io.ReadCloser, error) {
	switch name {
	case "shell":
		return runShellDir(ctx, args, dir)
	case ReadLinesTool:
		return runReadDir(args, dir)
	case LineInsertTool:
		return runLineInsertDir(args, dir)
	case LineReplaceTool:
		return runLineReplaceDir(args, dir)
	case StringReplace:
		return runStringReplaceDir(args, dir)
	case CheckPlainLanguageTool:
		return runCheckPlainLanguageDir(args, dir)
	case LoadSkillTool:
		return d.runLoadSkill(args)
	case SpoolWriteTool:
		return runSpoolWriteDir(args, dir)
	case AssetReadTool:
		return runAssetReadDir(args, dir)
	default:
		return nil, fmt.Errorf("unknown tool: %q", name)
	}
}

// withProjectDocs appends the project instructions that govern the file a file
// tool just opened — the AGENTS.md and CLAUDE.md files from that file's
// directory up to the working directory — so the model reads a repo's
// conventions alongside the first file it reads in that part of the tree.
// projectdoc.Message labels the block as repository instructions rather than
// user instructions, so the model can tell who is talking.
//
// A tool that is not a file tool passes through untouched, as does a file with
// no docs or one whose docs were already appended, so the common read stays a
// straight stream with no buffering.
func (d *Dispatcher) withProjectDocs(name string, args []byte, dir string, out io.ReadCloser) io.ReadCloser {
	path, ok := fileToolPath(name, args)
	if !ok {
		return out
	}
	abs, err := resolveEditPath(dir, path)
	if err != nil {
		return out
	}
	root := dir
	if root == "" {
		root, _ = os.Getwd()
	}
	block := projectdoc.Message(d.claimDocs(projectdoc.Find(abs, root), abs))
	if block == "" {
		return out
	}
	// The file tools build their output in memory, so buffering it here costs
	// nothing and the docs can land after it.
	body, _ := io.ReadAll(out)
	_ = out.Close()
	return &stringStream{strings.NewReader(string(body) + block)}
}

// claimDocs keeps the docs this dispatcher has not appended yet and records
// them as appended, so a session reads each instruction file once. A read of an
// instruction file itself never appends that file.
func (d *Dispatcher) claimDocs(docs []projectdoc.Doc, readPath string) []projectdoc.Doc {
	d.docsMu.Lock()
	defer d.docsMu.Unlock()
	fresh := make([]projectdoc.Doc, 0, len(docs))
	for _, doc := range docs {
		if doc.Path == readPath || d.docsSeen[doc.Path] {
			continue
		}
		if d.docsSeen == nil {
			d.docsSeen = make(map[string]bool, len(docs))
		}
		d.docsSeen[doc.Path] = true
		fresh = append(fresh, doc)
	}
	return fresh
}

// fileToolPath returns the path a file tool call works on. The read tool and
// the three edit tools all name their file, and each reads it before it
// answers. shell is left out: its argument is a program, not a path.
func fileToolPath(name string, args []byte) (string, bool) {
	switch name {
	case ReadLinesTool, LineInsertTool, LineReplaceTool, StringReplace:
	default:
		return "", false
	}
	var in struct {
		Path string `json:"path"`
	}
	if err := json.Unmarshal(args, &in); err != nil || strings.TrimSpace(in.Path) == "" {
		return "", false
	}
	return in.Path, true
}

// runLoadSkill returns a skill's body as a stream (with the conventional
// trailing exit-status line so the agent's tool handling is uniform). A
// filesystem skill is read from its SKILL.md; a built-in skill (sentinel Path
// under api.BuiltinPrefix, e.g. the plain-language, editing-remote-files,
// handoff, and history-search prompts) is served from memory, because the
// server is a single binary with no skill files in its build. It returns an
// error only when the skill is unknown or unreadable.
func (d *Dispatcher) runLoadSkill(args []byte) (io.ReadCloser, error) {
	var in struct {
		Name string `json:"name"`
	}
	if err := json.Unmarshal(args, &in); err != nil {
		return nil, fmt.Errorf("parse load_skill arguments: %w", err)
	}
	d.mu.RLock()
	skill, ok := d.skills[in.Name]
	d.mu.RUnlock()
	if !ok {
		return nil, fmt.Errorf("unknown skill: %q", in.Name)
	}
	var body string
	if strings.HasPrefix(skill.Path, api.BuiltinPrefix) {
		body, ok = builtinBody(skill.Name)
		if !ok {
			return nil, fmt.Errorf("read skill %q: no built-in body for %q", in.Name, skill.Path)
		}
	} else {
		data, err := os.ReadFile(skill.Path)
		if err != nil {
			return nil, fmt.Errorf("read skill %q: %w", in.Name, err)
		}
		body = string(data)
	}
	return &stringStream{strings.NewReader(body + "\nexit code: 0\n")}, nil
}

// builtinBody returns the in-memory body of a built-in skill by name. It is
// the counterpart to exec's discovery of built-in skills: skills compiled into
// the binary have no file to read, so their content lives here, keyed by the
// same sentinel path prefix.
func builtinBody(name string) (string, bool) {
	switch name {
	case humanize.SkillName:
		return humanize.Prompt(), true
	case remoteedit.SkillName:
		return remoteedit.Prompt(), true
	case historysearch.SkillName:
		return historysearch.Prompt(), true
	case handoff.SkillName:
		return handoff.Prompt(), true
	}
	return "", false
}

// IsBuiltinSkill reports whether name resolves to a skill body compiled into
// the binary. The agent marks such a load Whole so the model-view projection
// cannot cut it: a skill is a rule set, and half of one is not a rule set.
func IsBuiltinSkill(name string) bool {
	_, ok := builtinBody(name)
	return ok
}

// stringStream is an io.ReadCloser over an in-memory string.
type stringStream struct {
	*strings.Reader
}

func (s stringStream) Close() error { return nil }
