# agentcheck

> Is your local LLM actually agent-ready? One command to find out.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Zero dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](pyproject.toml)

You pulled a model, wired it into OpenClaw / Claude Code / an MCP client / your own agent — and it "kinda sucks": it narrates tool calls instead of making them, drops them mid-stream, ignores the results, or fires tools at questions like *"what is the capital of France?"*

`agentcheck` probes every model installed on your machine **through the same OpenAI-compatible API your agent uses**, and tells you which ones can actually drive an agent — and how to fix the ones that almost can.

```
$ agentcheck

agentcheck v0.1.0
endpoint http://localhost:11434 · ollama 0.9.6 · 2 model(s)

llama3.1:latest  (8.0B · Q4_K_M · ctx 131,072)
  ✓ tools API (non-streaming)          2/2
  ✓ streaming tool call                2/2
  ✓ strict schema (enum + required)    2/2
  ✓ tool selection (3 tools)           2/2
  ✗ no-tool restraint                  0/2   needlessly called search_files
  ✓ multi-turn (uses tool result)      2/2

  → ⚠️  READY WITH FIXES
     • Calls tools when none is needed (needlessly called search_files). Expect pointless
       tool loops in an agent. Lower the temperature your agent uses, or move to a larger model.
     ℹ Ollama serves a small context window by default (4,096) regardless of what the model
       supports — launch with OLLAMA_CONTEXT_LENGTH=32768 or set num_ctx in your agent.

qwen2.5-coder:7b  (7.6B · Q4_K_M · ctx 32,768)
  ✗ tools API (non-streaming)          0/2   tool call emitted as plain text: {"name": "get_weather", ...
  – streaming tool call              skipped

  → ❌ NOT AGENT-READY
     • The model emits the tool call as plain JSON text instead of the structured tool_calls
       field, so agents and MCP clients never see it. This is usually the runtime's chat
       template, not the model — upgrade the runtime and re-pull the model.

Summary
  ⚠️  READY WITH FIXES         llama3.1:latest
  ❌ NOT AGENT-READY          qwen2.5-coder:7b
```

Real output. Both of those models "support tools" on paper.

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
agentcheck                          # check every installed Ollama model
agentcheck llama3.1 qwen3:14b       # check specific models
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
| **tool selection** | Given several tools, it picks the wrong one. Agents expose *many* MCP tools. |
| **no-tool restraint** | It calls tools for questions that need none → pointless tool loops. |
| **multi-turn** | It calls the tool, then ignores the result. The agent loop dies here. |

Each behavioral check runs multiple trials (tool calling is stochastic) and reports flakiness, not just pass/fail. Failures map to specific, actionable diagnoses — runtime upgrade, quant bump, context setting, or "this model just can't."

## Supported runtimes

- **Ollama** (auto-detected, with model metadata: quant, params, context length)
- **Anything OpenAI-compatible** — LM Studio, llama.cpp server, vLLM, mlx_lm.server — via `--endpoint`

## Roadmap

- [ ] Parallel tool calls check
- [ ] Long-context tool recall (does it still call tools correctly with 30k tokens of history?)
- [ ] Per-agent profiles (`--profile openclaw` — checks tuned to what a specific framework needs)
- [ ] Quant comparison mode (`agentcheck qwen3:14b-q4_K_M qwen3:14b-q8_0 --compare`)
- [ ] Shareable results (opt-in community dataset: model × quant × runtime)

## Contributing

Issues and PRs welcome. The most valuable contribution right now: run it on your models and report surprising verdicts — every new failure mode makes the diagnoses smarter.

## License

MIT
