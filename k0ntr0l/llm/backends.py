"""LLM backends. K0NTR0L only needs `chat(messages, schema) -> (text, stats)`; any chat LLM works.

* OllamaBackend: native /api/chat (think=false, JSON-schema constrained `format`, prompt-cache friendly).
* OpenAICompatBackend: any OpenAI-compatible /v1/chat/completions server (llama.cpp, vLLM, LM Studio,
  OpenRouter, OpenAI...) using `response_format: json_schema` when supported.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request


def _post(url: str, body: dict, headers: dict | None = None, timeout: float = 300.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class OllamaBackend:
    def __init__(self, model: str = "qwen3.5:9b", host: str | None = None, threads: int | None = None,
                 temperature: float = 0.7, num_ctx: int = 16384, max_tokens: int = 600, extra: dict | None = None):
        self.model = model
        self.host = host or os.environ.get("OLLAMA_HOST_URL") or "http://127.0.0.1:11434"
        self.options = {"temperature": temperature, "num_ctx": num_ctx, "num_predict": max_tokens,
                        "presence_penalty": 0.0, "repeat_penalty": 1.0, **(extra or {})}
        if threads:
            self.options["num_thread"] = threads
        self.name = f"ollama:{model}"

    def chat(self, messages: list[dict], schema: dict | None = None, think: bool = False) -> tuple[str, dict]:
        opts = dict(self.options)
        if think:
            opts["num_predict"] = max(opts.get("num_predict", 0), 2048)   # room for the reasoning
        body = {"model": self.model, "messages": messages, "stream": False, "think": bool(think),
                "options": opts, "keep_alive": "30m"}
        if schema is not None:
            body["format"] = schema
        t0 = time.perf_counter()
        d = _post(self.host + "/api/chat", body)
        wall = time.perf_counter() - t0
        stats = {"wall_s": round(wall, 3), "prompt_tokens": d.get("prompt_eval_count", 0),
                 "cached_tokens": d.get("prompt_eval_cached_count", 0),
                 "prefill_s": round(d.get("prompt_eval_duration", 0) / 1e9, 3),
                 "gen_tokens": d.get("eval_count", 0), "decode_s": round(d.get("eval_duration", 0) / 1e9, 3)}
        if think:
            stats["thinking_chars"] = len(d["message"].get("thinking") or "")
        return d["message"].get("content", ""), stats

    def warm(self):
        _post(self.host + "/api/chat", {"model": self.model, "messages": [{"role": "user", "content": "hi"}],
                                        "stream": False, "think": False, "options": {"num_predict": 1, **self.options},
                                        "keep_alive": "30m"})


class OpenAICompatBackend:
    def __init__(self, model: str, base_url: str = "http://127.0.0.1:8080/v1", api_key: str | None = None,
                 temperature: float = 0.7, max_tokens: int = 600, use_schema: bool = True, extra: dict | None = None):
        self.model, self.base = model, base_url.rstrip("/")
        self.key = api_key or os.environ.get("OPENAI_API_KEY", "none")
        self.temperature, self.max_tokens, self.use_schema = temperature, max_tokens, use_schema
        self.extra = extra or {}          # e.g. {"reasoning_effort": "none", "presence_penalty": 0}
        self.name = f"openai:{model}"

    def chat(self, messages: list[dict], schema: dict | None = None, think: bool = False) -> tuple[str, dict]:
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": self.max_tokens if not think else max(self.max_tokens, 2048), **self.extra}
        if schema is not None and self.use_schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "plan", "schema": schema}}
        t0 = time.perf_counter()
        d = _post(self.base + "/chat/completions", body, {"Authorization": f"Bearer {self.key}"})
        u = d.get("usage", {})
        stats = {"wall_s": round(time.perf_counter() - t0, 3), "prompt_tokens": u.get("prompt_tokens", 0),
                 "gen_tokens": u.get("completion_tokens", 0)}
        return d["choices"][0]["message"].get("content", "") or "", stats

    def warm(self):
        pass


def make_backend(spec: str, **kw):
    """'ollama:qwen3.5:0.8b' or 'openai:<model>@<base_url>[|key=value...]', e.g.
    'openai:qwen3.5:0.8b@http://127.0.0.1:11434/v1|reasoning_effort=none|presence_penalty=0'."""
    spec, *opts = spec.split("|")
    extra = {}
    for o in opts:
        k_, _, v = o.partition("=")
        extra[k_] = json.loads(v) if v[:1] in "0123456789-[{" or v in ("true", "false") else v
    kind, _, rest = spec.partition(":")
    if kind == "ollama":
        model, _, host = rest.partition("@")
        if host:
            kw["host"] = host if host.startswith("http") else "http://" + host
        return OllamaBackend(model=model or "qwen3.5:9b", extra=extra or None, **kw)
    if kind == "openai":
        model, _, base = rest.partition("@")
        return OpenAICompatBackend(model=model, base_url=base or "http://127.0.0.1:8080/v1", extra=extra,
                                   **{k: v for k, v in kw.items() if k in ("temperature", "max_tokens")})
    raise ValueError(spec)
