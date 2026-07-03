"""Turn check results into a verdict, score, concrete fixes, and advisory notes."""

from .checks import WEIGHTS

READY = "ready"
FIXES = "fixes"
NOT_READY = "not_ready"

VERDICT_LABEL = {
    READY: "AGENT-READY",
    FIXES: "READY WITH FIXES",
    NOT_READY: "NOT AGENT-READY",
}

# Context agents actually need: OpenClaw docs recommend 64k; most agent
# frameworks ship system prompts that blow past 8k on their own.
MIN_AGENT_CTX = 16_384
GOOD_AGENT_CTX = 32_768


def score(results: list) -> int:
    """Weighted 0-100 score over the checks that actually ran."""
    ran = [r for r in results if r.trials]
    total = sum(WEIGHTS[r.id] for r in ran)
    if not total:
        return 0
    earned = sum(WEIGHTS[r.id] * r.rate for r in ran)
    return round(100 * earned / total)


def _profile(by_id: dict) -> str:
    """One-line capability profile derived from check groups."""
    def status(check_ids):
        ran = [by_id[c] for c in check_ids if c in by_id and by_id[c].trials]
        if not ran:
            return "not tested"
        return "✓" if all(r.status == "pass" for r in ran) else "✗"

    parts = [
        f"simple agents (few tools): {status(['tools_api', 'schema', 'multi_turn'])}",
        f"many MCP tools: {status(['selection', 'many_tools'])}",
        f"multi-step tasks: {status(['chain', 'parallel'])}",
        f"long sessions: {status(['long_context'])}",
    ]
    return " · ".join(parts)


def diagnose(results: list, meta, rt) -> tuple[str, int, str, list[str], list[str]]:
    """Return (verdict, score, profile, fixes, notes) for one model's CheckResults."""
    by_id = {r.id: r for r in results}
    fixes: list[str] = []
    notes: list[str] = []
    model_score = score(results)
    profile = _profile(by_id)

    tools_api = by_id.get("tools_api")

    if tools_api and tools_api.status == "fail":
        mode = tools_api.failure_mode
        if mode == "tools_unsupported":
            fixes.append(
                "This model has no tool support at all. Pull a tools-capable model instead "
                "(e.g. qwen3, llama3.1+, mistral-nemo, or an agent-tuned coder model)."
            )
        elif mode == "json_in_content":
            fixes.append(
                "The model emits the tool call as plain JSON text instead of the structured "
                "tool_calls field, so agents and MCP clients never see it. This is usually the "
                "runtime's chat template, not the model — upgrade the runtime and re-pull the "
                "model; if it persists, the model wasn't trained for the native tools API."
            )
        elif mode == "narrated":
            fixes.append(
                "The model describes what it would do instead of emitting a tool call — "
                "a chat-tuned model, not an agent one. Try an instruct/agent-tuned variant, "
                "or a larger model; small models at low quants often lose tool-call formatting."
            )
        else:
            fixes.append(
                f"Basic tool calling fails ({mode or 'unknown'}: {tools_api.failure_note}). "
                "This model cannot drive an agent as served. Try a different model or a higher-precision quant."
            )
        return NOT_READY, model_score, profile, fixes, notes

    for r in results:
        if r.id == "tools_api" or r.status == "skipped":
            continue
        if r.status not in ("fail", "flaky"):
            continue

        flaky = " (flaky: works sometimes)" if r.status == "flaky" else ""
        mode = r.failure_mode

        if r.id == "streaming":
            if mode == "stream_dropped" and rt.kind == "ollama":
                fixes.append(
                    f"Streaming tool calls get dropped{flaky} — a known issue on older Ollama "
                    f"(you're on {rt.version or 'an unknown version'}). Upgrade Ollama to the latest "
                    "release; until then configure your agent to use non-streaming responses "
                    "(stream: false), or it will silently lose tool calls."
                )
            else:
                fixes.append(
                    f"Tool calls break when streaming{flaky} ({mode}: {r.failure_note}). "
                    "Agents that stream (most do, including OpenClaw) will lose calls — "
                    "disable streaming in your agent config or upgrade the runtime."
                )
        elif r.id == "schema":
            fixes.append(
                f"Arguments don't respect the JSON schema{flaky} ({mode}: {r.failure_note}). "
                f"Schema fidelity drops at {meta.quantization or 'low'} quants — try a "
                "higher-precision quant (Q5_K_M / Q6_K / Q8_0) or a larger model."
            )
        elif r.id == "selection":
            fixes.append(
                f"Picks the wrong tool when several are available{flaky} ({r.failure_note}). "
                "Agents exposing many MCP tools will misfire — reduce the tool count, "
                "or use a larger / agent-tuned model."
            )
        elif r.id == "restraint":
            fixes.append(
                f"Calls tools when none is needed{flaky} ({r.failure_note}). "
                "Expect pointless tool loops in an agent. Lower the temperature your agent uses, "
                "or move to a larger model."
            )
        elif r.id == "multi_turn":
            fixes.append(
                f"Doesn't use tool results in its final answer{flaky} ({mode}: {r.failure_note}). "
                "The agent loop breaks after the first call — the model calls a tool, "
                "then ignores what came back. Usually a model-capability limit; try a larger model."
            )
        elif r.id == "many_tools":
            if mode == "wrong_args":
                fixes.append(
                    f"With 12 tools available it picks the right tool but botches the arguments{flaky} "
                    f"({r.failure_note}). Strict MCP servers reject type mismatches — "
                    "a higher-precision quant or larger model usually fixes this."
                )
            else:
                fixes.append(
                    f"With 12 tools available it picks the wrong one{flaky} ({r.failure_note}). "
                    "Real agents expose dozens of MCP tools — expect misfires. Reduce the tools "
                    "you expose, or use a larger / agent-tuned model."
                )
        elif r.id == "parallel":
            if mode == "single_call":
                fixes.append(
                    f"Handles only one tool call per turn ({r.failure_note}) — requests that "
                    "need several calls get half-done. Agents will need extra round-trips."
                )
            else:
                fixes.append(
                    f"Parallel tool calls fail{flaky} ({mode}: {r.failure_note})."
                )
        elif r.id == "chain":
            if mode == "skipped_step":
                fixes.append(
                    f"Guesses arguments instead of chaining tools ({r.failure_note}) — "
                    "multi-step tasks run on made-up inputs. A larger model usually fixes this."
                )
            else:
                fixes.append(
                    f"Can't chain two dependent tool calls{flaky} ({mode}: {r.failure_note}) — "
                    "any task needing more than one step will stall."
                )
        elif r.id == "arg_fidelity":
            fixes.append(
                f"Rewrites exact strings instead of copying them ({r.failure_note}) — "
                "file paths, IDs and URLs will silently point at the wrong thing. "
                "Common at low quants; try Q5_K_M or higher."
            )
        elif r.id == "long_context":
            if mode == "context_truncated":
                fixes.append(
                    f"Measured truncation: {r.failure_note}. The runtime is cutting your "
                    "conversation before the model sees it — launch Ollama with "
                    f"OLLAMA_CONTEXT_LENGTH={GOOD_AGENT_CTX} (or set num_ctx in your agent) and re-run."
                )
            else:
                fixes.append(
                    f"Stops calling tools once the conversation grows{flaky} ({r.failure_note}) — "
                    "long agent sessions will degrade even though short exchanges work."
                )

    # advisory notes (don't affect the verdict)
    if meta.context_length and meta.context_length < MIN_AGENT_CTX:
        notes.append(
            f"Model max context is {meta.context_length:,} tokens — below the {MIN_AGENT_CTX:,}+ "
            "agents typically need just for their system prompt and tool definitions."
        )
    long_ctx = by_id.get("long_context")
    long_ctx_ran = long_ctx is not None and long_ctx.trials
    if rt.kind == "ollama" and not long_ctx_ran:
        ctx = f"{min(meta.context_length, GOOD_AGENT_CTX):,}" if meta.context_length else "32,768"
        notes.append(
            "Ollama serves a small context window by default (4,096) regardless of what the model "
            f"supports — launch with OLLAMA_CONTEXT_LENGTH={ctx.replace(',', '')} or set num_ctx "
            "in your agent, or long agent prompts will be silently truncated."
        )
    elif rt.kind == "ollama" and long_ctx_ran and long_ctx.status == "pass":
        notes.append(
            "Handled a ~6k-token history without truncation (measured). OpenClaw-scale prompts "
            f"can still need more — consider OLLAMA_CONTEXT_LENGTH={GOOD_AGENT_CTX}+."
        )

    if model_score < 55:
        fixes.append(
            "Too many agent behaviors fail — this model can emit a tool call but can't "
            "sustain an agent loop. Consider it not agent-ready in practice."
        )
        return NOT_READY, model_score, profile, fixes, notes
    if fixes:
        return FIXES, model_score, profile, fixes, notes
    return READY, model_score, profile, fixes, notes
