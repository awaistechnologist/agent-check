# agentcheck

> Is your local LLM actually agent-ready? One command to find out.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Zero dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](pyproject.toml)

You pulled a model, wired it into OpenClaw / Claude Code / an MCP client / your own agent — and it "kinda sucks": it narrates tool calls instead of making them, drops them mid-stream, ignores the results, or fires tools at questions like *"what is the capital of France?"*

`agentcheck` probes every model installed on your machine **through the same OpenAI-compatible API your agent uses**, and tells you which ones can actually drive an agent — and how to fix the ones that almost can.

```
$ agentcheck llama3.1

agentcheck v0.1.0
endpoint http://localhost:11434 · ollama 0.9.6 · 1 model(s)

llama3.1:latest  (8.0B · Q4_K_M · ctx 131,072)
  ✓ tools API (non-streaming)          2/2
  ✓ streaming tool call                2/2
  ✓ strict schema (enum + required)    2/2
  ✓ tool selection (3 tools)           2/2
  ✗ tool selection (12 tools)          0/2   max_results='2' is not an integer
  ✗ no-tool restraint                  0/2   needlessly called search_files
  ✓ argument fidelity (exact strings)   2/2
  ✓ multi-turn (uses tool result)      2/2
  ✗ chained tool calls (2 steps)       0/2   guessed city='current city' instead of getting the location first
  ✓ parallel tool calls                2/2
  ✓ tool call after ~6k-token history   2/2

  → ⚠️  READY WITH FIXES · 68/100
     simple agents (few tools): ✓ · many MCP tools: ✗ · multi-step tasks: ✗ · long sessions: ✓
     • With 12 tools available it picks the right tool but botches the arguments
       (max_results='2' is not an integer). Strict MCP servers reject type mismatches.
     • Calls tools when none is needed (needlessly called search_files). Expect pointless
       tool loops in an agent.
     • Guesses arguments instead of chaining tools (guessed city='current city' instead of
       getting the location first) — multi-step tasks run on made-up inputs.
     ℹ Handled a ~6k-token history without truncation (measured).
```

Real output. This model "supports tools" on paper — and it does, right up until you give it a realistic tool count or a two-step task. Meanwhile `qwen2.5-coder:7b` on the same machine scores 0: it emits tool calls as plain JSON text that no agent ever sees, and `llama3.2:1b` lands at 46/100 with evidence like `guessed city='user'`.

## Why

Tool-calling failure is the #1 complaint about local models in agent setups — and it's invisible until your agent mysteriously stalls. Static leaderboards can't help you, because the failure depends on *your* stack: the model, the quantization, the runtime version, its chat template, streaming vs not, and your context settings. The same model can be agent-ready on one machine and broken on another.

So instead of a leaderboard, this is a **diagnostic**: it tests the exact endpoint your agent will call, on your hardware, as configured today.

## Install

```bash
pipx install agent-check        # or: uv tool install agent-check
```

Or run without installing:

```bash
uvx --from agent-check agentcheck
```

Zero dependencies — pure Python stdlib, 3.10+.

## Usage

```bash
agentcheck                          # check every installed Ollama model (11 checks)
agentcheck llama3.1 qwen3:14b       # check specific models
agentcheck --quick                  # six core checks only, much faster
agentcheck --endpoint http://localhost:1234   # LM Studio or any OpenAI-compatible server
agentcheck --trials 5               # more trials = better flakiness detection
agentcheck --json                   # machine-readable output
```

Exit codes are CI-friendly: `0` all ready · `1` ready with fixes · `2` any model not agent-ready.

## What it checks

| Check | What breaks in the real world when it fails |
|---|---|
| **tools API** | The model can't make a basic native tool call — or emits it as plain text your agent never sees. |
| **streaming tool call** | Tool calls are dropped when responses stream. Most agents stream. |
| **strict schema** | Arguments ignore `required` fields and `enum` values — common at Q4 quants. |
| **tool selection (3 tools)** | Given a few tools, it picks the wrong one. |
| **tool selection (12 tools)** | A realistic MCP-style tool surface with near-duplicate distractors (`search_files` vs `search_web` vs `search_notes`). This is where small models die. |
| **no-tool restraint** | It calls tools for questions that need none → pointless tool loops. |
| **argument fidelity** | It rewrites exact strings — file paths, IDs, URLs — instead of copying them. |
| **multi-turn** | It calls the tool, then ignores the result. The agent loop dies here. |
| **chained calls** | Two dependent steps (get location → get weather *there*). Models that guess the intermediate value run your task on made-up inputs. |
| **parallel calls** | "Tokyo *and* Paris" should be two calls, not one. |
| **long context** | Tool calling after ~6k tokens of history — and it **measures truncation** via `usage.prompt_tokens`, so "your runtime silently cut the prompt" is a finding, not a guess. |

Each behavioral check runs multiple trials (tool calling is stochastic) and reports flakiness, not just pass/fail. Results roll up into a weighted **0–100 score**, a capability profile (simple agents · many MCP tools · multi-step tasks · long sessions), and specific, actionable diagnoses — runtime upgrade, quant bump, context setting, or "this model just can't."

## Supported runtimes

- **Ollama** (auto-detected, with model metadata: quant, params, context length)
- **Anything OpenAI-compatible** — LM Studio, llama.cpp server, vLLM, mlx_lm.server — via `--endpoint`

## Roadmap

- [ ] Per-agent profiles (`--profile openclaw` — checks tuned to what a specific framework needs)
- [ ] Quant comparison mode (`agentcheck qwen3:14b-q4_K_M qwen3:14b-q8_0 --compare`)
- [ ] Deeper long-context tiers (16k / 32k / 64k)
- [ ] Shareable results (opt-in community dataset: model × quant × runtime)

## Contributing

Issues and PRs welcome. The most valuable contribution right now: run it on your models and report surprising verdicts — every new failure mode makes the diagnoses smarter.

## License

MIT
