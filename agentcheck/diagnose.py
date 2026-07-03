"""Turn check results into a verdict, concrete fixes, and advisory notes."""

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


def diagnose(results: list, meta, rt) -> tuple[str, list[str], list[str]]:
    """Return (verdict, fixes, notes) for one model's CheckResults."""
    by_id = {r.id: r for r in results}
    fixes: list[str] = []
    notes: list[str] = []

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
        return NOT_READY, fixes, notes

    hard_fails = 0
    for r in results:
        if r.id == "tools_api" or r.status == "skipped":
            continue
        if r.status == "fail":
            hard_fails += 1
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

    # advisory notes (don't affect the verdict)
    if meta.context_length and meta.context_length < MIN_AGENT_CTX:
        notes.append(
            f"Model max context is {meta.context_length:,} tokens — below the {MIN_AGENT_CTX:,}+ "
            "agents typically need just for their system prompt and tool definitions."
        )
    if rt.kind == "ollama":
        ctx = f"{min(meta.context_length, GOOD_AGENT_CTX):,}" if meta.context_length else "32,768"
        notes.append(
            "Ollama serves a small context window by default (4,096) regardless of what the model "
            f"supports — launch with OLLAMA_CONTEXT_LENGTH={ctx.replace(',', '')} or set num_ctx "
            "in your agent, or long agent prompts will be silently truncated."
        )

    if hard_fails >= 3:
        fixes.append(
            "Multiple agent behaviors fail hard — this model can emit a tool call but "
            "can't sustain an agent loop. Consider it not agent-ready in practice."
        )
        return NOT_READY, fixes, notes
    return (FIXES if fixes else READY), fixes, notes
