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


def check_multi_turn(rt, model, temperature, timeout) -> TrialOutcome:
    tools = [_weather_tool()]
    first = chat(rt, model, [WEATHER_PROMPT], tools, False, temperature, timeout)
    verdict = _judge_weather_call(first, stream=False)
    if not verdict.ok:
        return TrialOutcome(False, "no_first_call", "couldn't get a valid first tool call to continue from")
    call = first["tool_calls"][0]
    call_id = call["id"] or "call_0"
    messages = [
        WEATHER_PROMPT,
        {
            "role": "assistant",
            "content": first["content"] or None,
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": call["name"], "arguments": call["arguments"]},
            }],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": '{"temperature_c": 17, "conditions": "light rain"}',
        },
    ]
    final = chat(rt, model, messages, tools, False, temperature, timeout)
    if final["tool_calls"]:
        return TrialOutcome(False, "ignored_result", "called the tool again instead of answering")
    text = (final["content"] or "").lower()
    if "17" in text or "rain" in text:
        return TrialOutcome(True)
    return TrialOutcome(False, "ignored_result", f"answer ignores tool result: {text[:100]!r}")


CHECKS = [
    ("tools_api", "tools API (non-streaming)", check_tools_api),
    ("streaming", "streaming tool call", check_streaming),
    ("schema", "strict schema (enum + required)", check_schema),
    ("selection", "tool selection (3 tools)", check_selection),
    ("restraint", "no-tool restraint", check_restraint),
    ("multi_turn", "multi-turn (uses tool result)", check_multi_turn),
]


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
