"""Detect the local runtime (Ollama or any OpenAI-compatible server) and model metadata."""

from dataclasses import dataclass, field

from .http_client import get_json, post_json

OLLAMA_DEFAULT = "http://localhost:11434"


@dataclass
class ModelMeta:
    name: str
    parameter_size: str = ""
    quantization: str = ""
    context_length: int = 0
    capabilities: list = field(default_factory=list)

    @property
    def summary(self) -> str:
        parts = [p for p in (self.parameter_size, self.quantization) if p]
        if self.context_length:
            parts.append(f"ctx {self.context_length:,}")
        return " · ".join(parts)


@dataclass
class Runtime:
    endpoint: str  # base URL, e.g. http://localhost:11434
    kind: str  # "ollama" | "openai"
    version: str = ""

    @property
    def chat_url(self) -> str:
        return f"{self.endpoint}/v1/chat/completions"

    @property
    def label(self) -> str:
        if self.kind == "ollama":
            return f"ollama {self.version}".strip()
        return "openai-compatible"


def detect(endpoint: str) -> Runtime:
    """Identify what's listening at `endpoint`. Raises if nothing usable is."""
    endpoint = endpoint.rstrip("/")
    if endpoint.endswith("/v1"):
        endpoint = endpoint[:-3]
    try:
        v = get_json(f"{endpoint}/api/version", timeout=5)
        return Runtime(endpoint, "ollama", str(v.get("version", "")))
    except Exception:
        pass
    get_json(f"{endpoint}/v1/models", timeout=5)  # raises if unreachable
    return Runtime(endpoint, "openai")


def list_models(rt: Runtime) -> list[str]:
    if rt.kind == "ollama":
        tags = get_json(f"{rt.endpoint}/api/tags")
        models = []
        for m in tags.get("models", []):
            # skip Ollama cloud models — they aren't local inference
            if m.get("size") == 0 or m["name"].endswith("-cloud"):
                continue
            models.append(m["name"])
        return models
    data = get_json(f"{rt.endpoint}/v1/models")
    return [m["id"] for m in data.get("data", [])]


def model_meta(rt: Runtime, name: str) -> ModelMeta:
    meta = ModelMeta(name=name)
    if rt.kind != "ollama":
        return meta
    try:
        info = post_json(f"{rt.endpoint}/api/show", {"model": name}, timeout=30)
    except Exception:
        return meta
    details = info.get("details") or {}
    meta.parameter_size = details.get("parameter_size", "")
    meta.quantization = details.get("quantization_level", "")
    meta.capabilities = info.get("capabilities") or []
    for key, value in (info.get("model_info") or {}).items():
        if key.endswith(".context_length"):
            try:
                meta.context_length = int(value)
            except (TypeError, ValueError):
                pass
            break
    return meta
