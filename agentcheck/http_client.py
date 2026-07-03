"""Tiny stdlib-only HTTP helpers (no dependencies is a feature)."""

import json
import urllib.error
import urllib.request


class HTTPError(Exception):
    def __init__(self, status: int, body: str):
        self.status = status
        self.body = body
        super().__init__(f"HTTP {status}: {body[:200]}")


def _open(url: str, payload=None, timeout: float = 120):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(req, timeout=timeout)


def get_json(url: str, timeout: float = 10):
    try:
        with _open(url, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise HTTPError(e.code, e.read().decode(errors="replace")) from e


def post_json(url: str, payload, timeout: float = 120):
    try:
        with _open(url, payload, timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise HTTPError(e.code, e.read().decode(errors="replace")) from e


def post_sse(url: str, payload, timeout: float = 120):
    """POST and yield parsed JSON objects from an SSE ("data: {...}") stream."""
    try:
        with _open(url, payload, timeout) as r:
            for raw in r:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[len("data:"):].strip()
                if body == "[DONE]":
                    return
                yield json.loads(body)
    except urllib.error.HTTPError as e:
        raise HTTPError(e.code, e.read().decode(errors="replace")) from e
