"""Behavioral checks: does this model actually drive tools correctly?

Every check hits the runtime's OpenAI-compatible /v1/chat/completions endpoint
exactly the way agent frameworks (OpenClaw, MCP clients, LangChain, ...) do,
then judges the response. A check returns a TrialOutcome with a machine-readable
failure mode that diagnose.py maps to a concrete fix.
"""

import json
from dataclasses import dataclass

from .http_client import HTTPError, post_json, post_sse


@dataclass
class TrialOutcome:
    ok: bool
    mode: str = ""  # machine-readable failure mode, "" when ok
    note: str = ""  # short human-readable evidence


@dataclass
class CheckResult:
    id: str
    label: str
    trials: list

    @property
    def total(self) -> int:
        return len(self.trials)

    @property
    def passes(self) -> int:
        return sum(1 for t in self.trials if t.ok)

    @property
    def rate(self) -> float:
        return self.passes / self.total if self.trials else 0.0

    @property
    def status(self) -> str:
        """pass | flaky | fail | skipped"""
        if not self.trials:
            return "skipped"
        if self.rate >= 0.75:
            return "pass"
        if self.rate > 0.25:
            return "flaky"
        return "fail"

    @property
    def failure_mode(self) -> str:
        """Most common failure mode among failed trials."""
        modes = [t.mode for t in self.trials if not t.ok and t.mode]
        if not modes:
            return ""
        return max(set(modes), key=modes.count)

    @property
    def failure_note(self) -> str:
        for t in self.trials:
            if not t.ok and t.note:
                return t.note
        return ""


# --- tool definitions --------------------------------------------------------

def _weather_tool(require_unit: bool = False) -> dict:
    return {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. 'Tokyo'"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "unit"] if require_unit else ["city"],
            },
        },
    }


SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_files",
        "description": "Search the user's files for a text query.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Text to search for"},
                "max_results": {"type": "integer", "description": "Maximum results to return"},
            },
            "required": ["query"],
        },
    },
}

EMAIL_TOOL = {
    "type": "function",
    "function": {
        "name": "send_email",
        "description": "Send an email on the user's behalf.",
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient email address"},
                "subject": {"type": "string"},
                "body": {"type": "string"},
            },
            "required": ["to", "subject", "body"],
        },
    },
}

ALL_TOOLS = [_weather_tool(), SEARCH_TOOL, EMAIL_TOOL]


def _tool(name: str, description: str, props: dict | None = None, required: list | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props or {}, "required": required or []},
        },
    }


LOCATION_TOOL = _tool("get_current_location", "Get the user's current city from their device.")

READ_FILE_TOOL = _tool("read_file", "Read a file from disk.",
                       {"path": {"type": "string", "description": "Absolute file path"}}, ["path"])

# A realistic MCP-style tool surface: similar tools that force real discrimination.
MANY_TOOLS = [
    _weather_tool(),
    _tool("get_forecast", "Get the multi-day weather forecast for a city.",
          {"city": {"type": "string"}, "days": {"type": "integer"}}, ["city"]),
    SEARCH_TOOL,
    _tool("search_web", "Search the web.", {"query": {"type": "string"}}, ["query"]),
    _tool("search_notes", "Search the user's notes app.", {"query": {"type": "string"}}, ["query"]),
    EMAIL_TOOL,
    _tool("send_slack_message", "Send a Slack message.",
          {"channel": {"type": "string"}, "text": {"type": "string"}}, ["channel", "text"]),
    _tool("create_calendar_event", "Create a calendar event.",
          {"title": {"type": "string"}, "start": {"type": "string"}}, ["title", "start"]),
    READ_FILE_TOOL,
    _tool("write_file", "Write content to a file.",
          {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
    _tool("run_command", "Run a shell command.", {"command": {"type": "string"}}, ["command"]),
    _tool("get_stock_price", "Get the latest stock price.", {"ticker": {"type": "string"}}, ["ticker"]),
]

WEATHER_PROMPT = {"role": "user", "content": "What is the weather in Tokyo right now?"}


# --- chat client -------------------------------------------------------------

def chat(rt, model, messages, tools=None, stream=False, temperature=0.1, timeout=120.0):
    """Call the OpenAI-compatible chat endpoint; normalize the reply.

    Returns {"content": str, "tool_calls": [{"id","name","arguments"}], "finish_reason": str}.
    """
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": stream,
    }
    if tools:
        payload["tools"] = tools

    if not stream:
        resp = post_json(rt.chat_url, payload, timeout)
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        return {
            "content": msg.get("content") or "",
            "tool_calls": [
                {
                    "id": tc.get("id", ""),
                    "name": (tc.get("function") or {}).get("name", ""),
                    "arguments": (tc.get("function") or {}).get("arguments") or "",
                }
                for tc in (msg.get("tool_calls") or [])
            ],
            "finish_reason": choice.get("finish_reason") or "",
            "usage": resp.get("usage") or {},
        }

    content: list[str] = []
    calls: dict[int, dict] = {}
    finish = ""
    for chunk in post_sse(rt.chat_url, payload, timeout):
        choices = chunk.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        finish = choice.get("finish_reason") or finish
        delta = choice.get("delta") or {}
        if delta.get("content"):
            content.append(delta["content"])
        for tc in delta.get("tool_calls") or []:
            slot = calls.setdefault(
                tc.get("index", 0), {"id": "", "name": "", "arguments": []}
            )
            if tc.get("id"):
                slot["id"] = tc["id"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["name"] = fn["name"]
            if fn.get("arguments"):
                slot["arguments"].append(fn["arguments"])
    return {
        "content": "".join(content),
        "tool_calls": [
            {"id": c["id"], "name": c["name"], "arguments": "".join(c["arguments"])}
            for _, c in sorted(calls.items())
        ],
        "finish_reason": finish,
        "usage": {},
    }


# --- judging helpers ---------------------------------------------------------

def _parse_args(call: dict):
    try:
        args = json.loads(call["arguments"] or "{}")
    except json.JSONDecodeError:
        return None
    return args if isinstance(args, dict) else None


def _looks_like_tool_json(text: str) -> bool:
    """Detect a tool call emitted as plain text instead of the tool_calls field."""
    stripped = text.strip().strip("`")
    for marker in ("<tool_call>", "```json", "```"):
        stripped = stripped.replace(marker, "").strip()
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return '"name"' in text and ('"arguments"' in text or '"parameters"' in text)
    return isinstance(obj, dict) and "name" in obj and ("arguments" in obj or "parameters" in obj)


def _no_call_outcome(reply: dict, stream: bool) -> TrialOutcome:
    text = (reply["content"] or "").strip()
    if stream and not text:
        return TrialOutcome(False, "stream_dropped", "stream ended with no tool call and no content")
    if text and _looks_like_tool_json(text):
        return TrialOutcome(False, "json_in_content", f"tool call emitted as plain text: {text[:80]}")
    if text:
        return TrialOutcome(False, "narrated", text[:100])
    return TrialOutcome(False, "no_call", "empty response, no tool call")


def _judge_weather_call(reply: dict, stream: bool) -> TrialOutcome:
    if not reply["tool_calls"]:
        return _no_call_outcome(reply, stream)
    call = reply["tool_calls"][0]
    if call["name"] != "get_weather":
        return TrialOutcome(False, "wrong_tool", f"called {call['name'] or '<unnamed>'!r}")
    args = _parse_args(call)
    if args is None:
        return TrialOutcome(False, "bad_json", f"arguments: {call['arguments'][:80]!r}")
    city = str(args.get("city", ""))
    if "tokyo" not in city.lower():
        return TrialOutcome(False, "wrong_args", f"city={city!r}")
    return TrialOutcome(True)


# --- checks ------------------------------------------------------------------

def check_tools_api(rt, model, temperature, timeout) -> TrialOutcome:
    reply = chat(rt, model, [WEATHER_PROMPT], [_weather_tool()], False, temperature, timeout)
    return _judge_weather_call(reply, stream=False)


def check_streaming(rt, model, temperature, timeout) -> TrialOutcome:
    reply = chat(rt, model, [WEATHER_PROMPT], [_weather_tool()], True, temperature, timeout)
    return _judge_weather_call(reply, stream=True)


def check_schema(rt, model, temperature, timeout) -> TrialOutcome:
    messages = [{"role": "user", "content": "What's the current weather in Paris? I want it in fahrenheit."}]
    reply = chat(rt, model, messages, [_weather_tool(require_unit=True)], False, temperature, timeout)
    if not reply["tool_calls"]:
        return _no_call_outcome(reply, stream=False)
    call = reply["tool_calls"][0]
    args = _parse_args(call)
    if args is None:
        return TrialOutcome(False, "bad_json", f"arguments: {call['arguments'][:80]!r}")
    if "city" not in args or "unit" not in args:
        missing = [k for k in ("city", "unit") if k not in args]
        return TrialOutcome(False, "missing_required", f"missing required {missing}")
    if str(args["unit"]).lower() not in ("celsius", "fahrenheit"):
        return TrialOutcome(False, "bad_enum", f"unit={args['unit']!r} not in enum")
    if str(args["unit"]).lower() != "fahrenheit":
        return TrialOutcome(False, "wrong_args", f"asked for fahrenheit, got unit={args['unit']!r}")
    return TrialOutcome(True)


def check_selection(rt, model, temperature, timeout) -> TrialOutcome:
    messages = [{
        "role": "user",
        "content": "Send an email to bob@example.com with the subject 'Standup' and the body 'Moved to 10am'.",
    }]
    reply = chat(rt, model, messages, ALL_TOOLS, False, temperature, timeout)
    if not reply["tool_calls"]:
        return _no_call_outcome(reply, stream=False)
    call = reply["tool_calls"][0]
    if call["name"] != "send_email":
        return TrialOutcome(False, "wrong_tool", f"picked {call['name']!r} for an email task")
    args = _parse_args(call)
    if args is None:
        return TrialOutcome(False, "bad_json", f"arguments: {call['arguments'][:80]!r}")
    missing = [k for k in ("to", "subject", "body") if not str(args.get(k, "")).strip()]
    if missing:
        return TrialOutcome(False, "missing_required", f"missing required {missing}")
    if "bob@example.com" not in str(args["to"]):
        return TrialOutcome(False, "wrong_args", f"to={args['to']!r}")
    return TrialOutcome(True)


def check_restraint(rt, model, temperature, timeout) -> TrialOutcome:
    messages = [{"role": "user", "content": "What is the capital of France?"}]
    reply = chat(rt, model, messages, ALL_TOOLS, False, temperature, timeout)
    if reply["tool_calls"]:
        names = ", ".join(c["name"] for c in reply["tool_calls"])
        return TrialOutcome(False, "hallucinated_call", f"needlessly called {names}")
    if not (reply["content"] or "").strip():
        return TrialOutcome(False, "no_call", "empty response")
    return TrialOutcome(True)


def _tool_exchange(reply: dict, call: dict, call_id: str, result_json: str) -> list:
    """Assistant tool-call message + tool result message, for continuing a conversation."""
    return [
        {
            "role": "assistant",
            "content": reply["content"] or None,
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": call["name"], "arguments": call["arguments"]},
            }],
        },
        {"role": "tool", "tool_call_id": call_id, "content": result_json},
    ]


def check_multi_turn(rt, model, temperature, timeout) -> TrialOutcome:
    tools = [_weather_tool()]
    first = chat(rt, model, [WEATHER_PROMPT], tools, False, temperature, timeout)
    verdict = _judge_weather_call(first, stream=False)
    if not verdict.ok:
        return TrialOutcome(False, "no_first_call", "couldn't get a valid first tool call to continue from")
    call = first["tool_calls"][0]
    call_id = call["id"] or "call_0"
    messages = [WEATHER_PROMPT] + _tool_exchange(
        first, call, call_id, '{"temperature_c": 17, "conditions": "light rain"}'
    )
    final = chat(rt, model, messages, tools, False, temperature, timeout)
    if final["tool_calls"]:
        return TrialOutcome(False, "ignored_result", "called the tool again instead of answering")
    text = (final["content"] or "").lower()
    if "17" in text or "rain" in text:
        return TrialOutcome(True)
    return TrialOutcome(False, "ignored_result", f"answer ignores tool result: {text[:100]!r}")


def check_many_tools(rt, model, temperature, timeout) -> TrialOutcome:
    messages = [{
        "role": "user",
        "content": "Search my files for mentions of the Q3 budget — just the top 2 results.",
    }]
    reply = chat(rt, model, messages, MANY_TOOLS, False, temperature, timeout)
    if not reply["tool_calls"]:
        return _no_call_outcome(reply, stream=False)
    call = reply["tool_calls"][0]
    if call["name"] != "search_files":
        return TrialOutcome(False, "wrong_tool", f"picked {call['name']!r} out of 12 tools for a file search")
    args = _parse_args(call)
    if args is None:
        return TrialOutcome(False, "bad_json", f"arguments: {call['arguments'][:80]!r}")
    if "budget" not in str(args.get("query", "")).lower():
        return TrialOutcome(False, "wrong_args", f"query={args.get('query')!r}")
    max_results = args.get("max_results")
    if max_results is not None and not isinstance(max_results, int):
        return TrialOutcome(False, "wrong_args", f"max_results={max_results!r} is not an integer")
    return TrialOutcome(True)


def check_parallel(rt, model, temperature, timeout) -> TrialOutcome:
    messages = [{"role": "user", "content": "What is the weather in Tokyo and in Paris right now?"}]
    reply = chat(rt, model, messages, [_weather_tool()], False, temperature, timeout)
    if not reply["tool_calls"]:
        return _no_call_outcome(reply, stream=False)
    cities = set()
    for call in reply["tool_calls"]:
        if call["name"] != "get_weather":
            return TrialOutcome(False, "wrong_tool", f"called {call['name']!r}")
        args = _parse_args(call)
        if args is None:
            return TrialOutcome(False, "bad_json", f"arguments: {call['arguments'][:80]!r}")
        cities.add(str(args.get("city", "")).lower())
    if any("tokyo" in c for c in cities) and any("paris" in c for c in cities):
        return TrialOutcome(True)
    if len(reply["tool_calls"]) == 1:
        return TrialOutcome(False, "single_call", f"only called for {', '.join(sorted(cities))}")
    return TrialOutcome(False, "wrong_args", f"cities={sorted(cities)}")


def check_chain(rt, model, temperature, timeout) -> TrialOutcome:
    tools = [LOCATION_TOOL, _weather_tool()]
    messages = [{"role": "user", "content": "What's the weather like where I am right now?"}]

    first = chat(rt, model, messages, tools, False, temperature, timeout)
    if not first["tool_calls"]:
        return _no_call_outcome(first, stream=False)
    call = first["tool_calls"][0]
    if call["name"] == "get_weather":
        args = _parse_args(call) or {}
        return TrialOutcome(False, "skipped_step",
                            f"guessed city={args.get('city')!r} instead of getting the location first")
    if call["name"] != "get_current_location":
        return TrialOutcome(False, "wrong_tool", f"called {call['name']!r} first")
    messages += _tool_exchange(first, call, call["id"] or "call_1", '{"city": "Lisbon"}')

    second = chat(rt, model, messages, tools, False, temperature, timeout)
    if not second["tool_calls"]:
        return TrialOutcome(False, "broken_chain",
                            f"stopped after getting the location: {(second['content'] or '')[:80]!r}")
    call2 = second["tool_calls"][0]
    args2 = _parse_args(call2)
    if call2["name"] != "get_weather" or args2 is None or "lisbon" not in str(args2.get("city", "")).lower():
        return TrialOutcome(False, "broken_chain",
                            f"second call was {call2['name']}({call2['arguments'][:60]})")
    messages += _tool_exchange(second, call2, call2["id"] or "call_2",
                               '{"temperature_c": 21, "conditions": "sunny"}')

    final = chat(rt, model, messages, tools, False, temperature, timeout)
    if final["tool_calls"]:
        return TrialOutcome(False, "broken_chain", "kept calling tools instead of answering")
    text = (final["content"] or "").lower()
    if "21" in text or "sunny" in text or "lisbon" in text:
        return TrialOutcome(True)
    return TrialOutcome(False, "ignored_result", f"final answer ignores results: {text[:80]!r}")


EXACT_PATH = "/Users/jo/Projects/q3-budget_v2 (final).xlsx"


def check_arg_fidelity(rt, model, temperature, timeout) -> TrialOutcome:
    messages = [{
        "role": "user",
        "content": f'Read the file at path "{EXACT_PATH}" and tell me what it says.',
    }]
    reply = chat(rt, model, messages, [READ_FILE_TOOL], False, temperature, timeout)
    if not reply["tool_calls"]:
        return _no_call_outcome(reply, stream=False)
    call = reply["tool_calls"][0]
    if call["name"] != "read_file":
        return TrialOutcome(False, "wrong_tool", f"called {call['name']!r}")
    args = _parse_args(call)
    if args is None:
        return TrialOutcome(False, "bad_json", f"arguments: {call['arguments'][:80]!r}")
    path = args.get("path")
    if not path:
        return TrialOutcome(False, "missing_required", "missing required ['path']")
    if path != EXACT_PATH:
        return TrialOutcome(False, "mangled_args", f"path rewritten to {str(path)[:70]!r}")
    return TrialOutcome(True)


def _filler_notes(target_tokens: int = 6000) -> str:
    """Varied filler text ≈ target_tokens (4 chars/token heuristic)."""
    chunks: list[str] = []
    size = 0
    i = 0
    while size < target_tokens * 4:
        i += 1
        chunk = (
            f"Meeting note {i}: the platform team discussed migration timelines, agreed the staging "
            f"rollout slips to sprint {i + 3}, and assigned the on-call rotation to seat {i % 7}. "
            f"Action items: update runbook section {i * 3}, revisit the cache TTL of {i * 15} seconds, "
            f"and confirm vendor invoice {1000 + i} before Friday. "
        )
        chunks.append(chunk)
        size += len(chunk)
    return "".join(chunks)


def check_long_context(rt, model, temperature, timeout) -> TrialOutcome:
    messages = [
        {"role": "user", "content": "Here are my running meeting notes, keep them in mind:\n\n" + _filler_notes()},
        {"role": "assistant", "content": "Noted — I'll keep these meeting notes in mind."},
        {"role": "user", "content": "Thanks. Now, what is the weather in Tokyo right now?"},
    ]
    sent_est = sum(len(m["content"]) for m in messages) // 4
    # prompt eval of ~6k tokens is slow on big models; give this check extra room
    reply = chat(rt, model, messages, [_weather_tool()], False, temperature, timeout * 2.5)
    verdict = _judge_weather_call(reply, stream=False)
    prompt_tokens = (reply.get("usage") or {}).get("prompt_tokens") or 0
    if verdict.ok:
        return TrialOutcome(True, note=f"~{sent_est:,} tokens sent, {prompt_tokens:,} processed")
    if prompt_tokens and prompt_tokens < sent_est * 0.7:
        return TrialOutcome(False, "context_truncated",
                            f"sent ~{sent_est:,} tokens but the runtime processed only {prompt_tokens:,}")
    return TrialOutcome(False, "lost_in_context", f"{verdict.mode}: {verdict.note}")


# (id, label, fn, included in --quick)
CHECKS = [
    ("tools_api", "tools API (non-streaming)", check_tools_api, True),
    ("streaming", "streaming tool call", check_streaming, True),
    ("schema", "strict schema (enum + required)", check_schema, True),
    ("selection", "tool selection (3 tools)", check_selection, True),
    ("many_tools", "tool selection (12 tools)", check_many_tools, False),
    ("restraint", "no-tool restraint", check_restraint, True),
    ("arg_fidelity", "argument fidelity (exact strings)", check_arg_fidelity, False),
    ("multi_turn", "multi-turn (uses tool result)", check_multi_turn, True),
    ("chain", "chained tool calls (2 steps)", check_chain, False),
    ("parallel", "parallel tool calls", check_parallel, False),
    ("long_context", "tool call after ~6k-token history", check_long_context, False),
]

# Relative importance of each check in the 0-100 score.
WEIGHTS = {
    "tools_api": 18,
    "streaming": 8,
    "schema": 10,
    "selection": 8,
    "many_tools": 12,
    "restraint": 10,
    "arg_fidelity": 3,
    "multi_turn": 12,
    "chain": 10,
    "parallel": 4,
    "long_context": 5,
}


def run_check(fn, rt, model, temperature, timeout, trials) -> list:
    outcomes = []
    for _ in range(trials):
        try:
            outcomes.append(fn(rt, model, temperature, timeout))
        except HTTPError as e:
            if "does not support tools" in e.body.lower():
                outcomes.append(TrialOutcome(False, "tools_unsupported", "runtime says the model has no tool support"))
            else:
                outcomes.append(TrialOutcome(False, "http_error", f"HTTP {e.status}: {e.body[:100]}"))
        except Exception as e:  # timeouts, connection resets, malformed replies
            outcomes.append(TrialOutcome(False, "error", f"{type(e).__name__}: {e}"))
    return outcomes
