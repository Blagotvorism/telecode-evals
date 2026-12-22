"""Target interface and the shared request/response types (SPEC §5)."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from telecode_evals.dataset import Item

Status = Literal["ok", "error", "refusal", "skipped"]

FORBIDDEN_PARAMS = ("temperature", "top_p", "top_k")


class Usage(BaseModel):
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    batch: bool = False


class Response(BaseModel):
    """What a target answered for one example (one repeat)."""

    output: str | dict[str, Any] | list[Any] | None = ""
    usage: list[Usage] = Field(default_factory=list)
    cost_usd: float | None = None
    latency_ms: float | None = None
    stop_reason: str | None = None
    status: Status = "ok"
    error: str | None = None
    refusal_category: str | None = None
    cached: bool = False
    steps: dict[str, Any] = Field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return self.status != "ok"

    def output_text(self) -> str:
        if self.output is None:
            return ""
        if isinstance(self.output, str):
            return self.output
        return json.dumps(self.output, ensure_ascii=False)


class RequestError(ValueError):
    """A request built by a target or an entry point is not acceptable."""


class ClaudeRequest(BaseModel):
    """A Messages API request built by a target; sent by batch.py or direct.py."""

    params: dict[str, Any]
    step: str = "main"
    repeat: int = 0

    def key(self) -> str:
        """Cache key: the request itself plus the repeat number (SPEC §7)."""
        material = json.dumps(
            {"params": self.params, "repeat": self.repeat},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    @property
    def model(self) -> str:
        return str(self.params.get("model", ""))

    @property
    def max_tokens(self) -> int:
        return int(self.params.get("max_tokens", 0))


def validate_request_params(params: Any, origin: str) -> dict[str, Any]:
    """Check a request that came from outside (entry point, python function)."""
    if not isinstance(params, dict):
        raise RequestError(f"{origin}: `anthropic_request` must be a JSON object")
    for key in FORBIDDEN_PARAMS:
        if key in params:
            raise RequestError(
                f"{origin}: `{key}` is not allowed — current Claude models reject sampling "
                "parameters; use output_config.effort"
            )
    for key in ("model", "max_tokens", "messages"):
        if key not in params:
            raise RequestError(f"{origin}: `anthropic_request` lacks `{key}`")
    for key in ("stream", "fallbacks", "speed"):
        if key in params:
            raise RequestError(f"{origin}: `{key}` is not supported in evaluation requests")
    messages = params["messages"]
    if not isinstance(messages, list) or not messages:
        raise RequestError(f"{origin}: `messages` must be a non-empty list")
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "user":
        raise RequestError(
            f"{origin}: the last message must come from the user (assistant prefill is rejected)"
        )
    return params


class StepResult(BaseModel):
    """The answer to one Claude request, as seen by the target that built it."""

    step: str
    model: str
    text: str = ""
    usage: Usage | None = None
    status: Status = "ok"
    error: str | None = None
    stop_reason: str | None = None
    refusal_category: str | None = None
    latency_ms: float | None = None
    cached: bool = False


class Done(BaseModel):
    """A target has finished an example (possibly without any Claude request)."""

    output: str | dict[str, Any] | list[Any] | None = ""
    usage: list[Usage] = Field(default_factory=list)
    cost_usd: float | None = None
    latency_ms: float | None = None
    status: Status = "ok"
    error: str | None = None


@runtime_checkable
class Target(Protocol):
    """A target that answers by itself (no Claude requests through the engine)."""

    async def invoke(self, item: Item, repeat: int) -> Response: ...

    def cache_material(self, item: Item, repeat: int) -> str | None: ...


@runtime_checkable
class ClaudeTarget(Protocol):
    """A target that builds Claude requests; the engine sends them (batch or --fast)."""

    async def build_request(
        self, item: Item, repeat: int, previous: list[StepResult]
    ) -> ClaudeRequest | Done: ...


def cache_key_for(material: str) -> str:
    return hashlib.sha256(material.encode("utf-8")).hexdigest()
