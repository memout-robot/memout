"""Provider-agnostic model layer.

Start on a local open-weight VLM (vLLM) to get the pipeline running; switching
to GPT-6 should be a config change. The closed-loop sim issues a lot of calls
(once every few dozen steps x 26 tasks x N trials), so hosted-API cost and rate
limits become the bottleneck.
"""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from .tools import Tool, to_openai_schema


@dataclass
class ModelResponse:
    text: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    reasoning_tokens: int = 0
    reasoning: str = ""
    reasoning_details: list[dict] = field(default_factory=list)


class Model(ABC):
    name: str = ""

    @abstractmethod
    def generate(
        self,
        messages: list[dict],
        tools: list[Tool] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        ...


class DummyModel(Model):
    """Calls no model. Validates the pipeline without a GPU or an endpoint.

    mode:
      first   always answer A  -- deterministic, easy to diff
      random  seeded random    -- gives a chance-level reference
    """

    def __init__(self, mode: str = "first", seed: int = 0, choices: str = "ABCD",
                 **kwargs: Any) -> None:   # swallow keys meant for other backends
        self.name = f"dummy:{mode}"
        self.mode = mode
        self.choices = choices
        self._rng = random.Random(seed)

    def generate(self, messages, tools=None, **kwargs) -> ModelResponse:
        if self.mode == "random":
            text = self._rng.choice(self.choices)
        else:
            text = self.choices[0]
        return ModelResponse(text=text)


class VLLMModel(Model):
    """Local open-weight VLM behind vLLM's OpenAI-compatible server. Default backend.

    Uses only the standard library: not worth a dependency for one POST.
    Image inputs ride in messages as image_url data URIs, assembled by the caller.
    """

    def __init__(
        self,
        base_url: str = "",
        model: str = "",
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_s: float = 120.0,
        reasoning: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.base_url = (base_url or os.environ.get("VLLM_BASE_URL", "")).rstrip("/")
        self.name = model or os.environ.get("VLLM_MODEL", "")
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.reasoning = reasoning

    def _request_body(self, messages, tools=None, **kwargs) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.name,
            "messages": messages,
            "temperature": kwargs.get("temperature", self.temperature),
        }
        body[kwargs.get("_tokens_field", "max_tokens")] = kwargs.get(
            "max_tokens", self.max_tokens)
        reasoning = kwargs.get("reasoning", self.reasoning)
        if reasoning is not None:
            body["reasoning"] = reasoning
        if tools:
            body["tools"] = to_openai_schema(tools)
        return body

    @staticmethod
    def _response_from_payload(out: dict, latency_s: float) -> ModelResponse:
        choice = out["choices"][0]["message"]
        usage = out.get("usage", {})
        reasoning = choice.get("reasoning") or choice.get("reasoning_content") or ""
        return ModelResponse(
            text=choice.get("content") or "",
            tool_calls=choice.get("tool_calls") or [],
            tokens_in=usage.get("prompt_tokens", 0),
            tokens_out=usage.get("completion_tokens", 0),
            latency_s=latency_s,
            reasoning_tokens=(usage.get("completion_tokens_details") or {})
            .get("reasoning_tokens", 0),
            cost_usd=float(usage.get("cost") or 0.0),
            reasoning=str(reasoning)[:4000],
            reasoning_details=choice.get("reasoning_details") or [],
        )

    def generate(self, messages, tools=None, **kwargs) -> ModelResponse:
        if not self.base_url:
            raise RuntimeError(
                "VLLMModel.base_url is unset (config model.base_url or $VLLM_BASE_URL)"
            )
        body = self._request_body(messages, tools=tools, **kwargs)

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            out = json.loads(resp.read())
        latency = time.time() - t0

        return self._response_from_payload(out, latency_s=latency)


# A provider stores only public connection metadata and the *name* of the
# variable holding its credential.  The secret itself stays in the environment.
PROVIDERS: dict[str, dict[str, str]] = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "key_env": "OPEN_ROUTER_KEY",
    },
    "abaka": {
        "base_url": "https://app-us.ppapi.ai/v1",
        "key_env": "ABAKA_API_KEY",
    },
}


def provider(name: str = "auto") -> dict[str, str]:
    """Return API settings, preferring explicit env overrides.

    ``auto`` selects the provider whose key is present.  This makes the same
    checkout work with an older ABAKA cluster setup and a newer OpenRouter
    setup, while ``ROBOMEM_BASE_URL`` plus ``ROBOMEM_KEY_ENV`` can describe any
    other OpenAI-compatible gateway.
    """
    explicit_url = os.environ.get("ROBOMEM_BASE_URL")
    explicit_key_env = os.environ.get("ROBOMEM_KEY_ENV")
    if explicit_url:
        return {
            "base_url": explicit_url,
            "key_env": explicit_key_env or "ROBOMEM_API_KEY",
        }

    selected = os.environ.get("ROBOMEM_PROVIDER", name)
    if selected == "auto":
        selected = next(
            (candidate for candidate in ("openrouter", "abaka")
             if os.environ.get(PROVIDERS[candidate]["key_env"])),
            "abaka",
        )
    if selected not in PROVIDERS:
        raise ValueError(
            f"unknown provider {selected!r}; expected one of {sorted(PROVIDERS)} or 'auto'"
        )
    settings = dict(PROVIDERS[selected])
    if explicit_key_env:
        settings["key_env"] = explicit_key_env
    return settings


class APIModel(VLLMModel):
    """A hosted OpenAI-compatible endpoint, such as GPT-6.

    The wire format is the same as vLLM's, so only credential handling differs.
    Config carries the *name* of the environment variable, never the secret:

        model:
          backend: api
          base_url: https://.../v1
          model: gpt-6
          key_env: ROBOMEM_API_KEY

    The value is read at call time from the environment, so it never reaches a
    config file, a config snapshot in a run directory, a job script, or a log.
    See docs/SECRETS.md for where to keep it on the cluster.
    """

    def __init__(self, base_url: str = "", model: str = "",
                 key_env: str = "ROBOMEM_API_KEY",
                 max_tokens_param: str = "auto", **kwargs: Any) -> None:
        self.key_env = key_env
        self.max_tokens_param = max_tokens_param
        super().__init__(base_url=base_url, model=model, api_key="", **kwargs)

    def _tokens_field(self) -> str:
        """Reasoning models reject `max_tokens` and want `max_completion_tokens`.

        gpt-6-astra answers a request carrying max_tokens with HTTP 400,
        "Unsupported parameter", so the field is chosen by model id unless the
        config pins it.
        """
        if self.max_tokens_param != "auto":
            return self.max_tokens_param
        name = (self.name or "").lower()
        # Gateways use provider/model ids and normalise this parameter back to
        # max_tokens.  Direct reasoning-model endpoints require the longer name.
        if "/" in name:
            return "max_tokens"
        reasoning = name.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
        return "max_completion_tokens" if reasoning else "max_tokens"

    def _key(self) -> str:
        key = os.environ.get(self.key_env, "")
        if not key:
            raise RuntimeError(
                f"${self.key_env} is unset, so the API cannot be called. Put the "
                f"secret in ~/.config/robomem/env (mode 600) as "
                f"{self.key_env}=...; scripts/run_gpu.sbatch sources that file. "
                f"See docs/SECRETS.md."
            )
        return key

    def generate(self, messages, tools=None, **kwargs) -> ModelResponse:
        self.api_key = self._key()          # fetched per call, never stored in config
        return super().generate(messages, tools=tools,
                                _tokens_field=self._tokens_field(), **kwargs)


def _file_backend(**kwargs: Any) -> Model:
    from .file_model import FileModel          # imported lazily; it is a dev tool
    return FileModel(**kwargs)


_BACKENDS = {"dummy": DummyModel, "vllm": VLLMModel, "api": APIModel,
             "file": _file_backend}


def build_model(backend: str = "dummy", **kwargs: Any) -> Model:
    if backend not in _BACKENDS:
        raise KeyError(f"unknown model backend: {backend!r}; available: {sorted(_BACKENDS)}")
    return _BACKENDS[backend](**kwargs)
