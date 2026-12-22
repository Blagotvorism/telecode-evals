"""Anthropic SDK client and parsing of Messages API answers (shared by batch.py and direct.py)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import anthropic
import httpx2

from telecode_evals.targets.base import ClaudeRequest, StepResult, Usage

HttpClientFactory = Callable[[], httpx2.AsyncClient]


class ClaudeUnavailable(RuntimeError):
    """No credentials or the client could not be created."""


def make_client(
    timeout_s: float = 60, http_client_factory: HttpClientFactory | None = None
) -> anthropic.AsyncAnthropic:
    """SDK client without built-in retries (retries are ours, SPEC §5)."""
    kwargs: dict[str, Any] = {"max_retries": 0, "timeout": timeout_s}
    if http_client_factory is not None:
        kwargs["http_client"] = http_client_factory()
    try:
        return anthropic.AsyncAnthropic(**kwargs)
    except Exception as exc:  # the SDK raises different errors for missing credentials
        raise ClaudeUnavailable(
            "cannot create the Anthropic client — set ANTHROPIC_API_KEY (environment or .env) "
            f"or sign in with `ant auth login`: {exc}"
        ) from exc


def _text(content: Any) -> str:
    parts: list[str] = []
    for block in content or []:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def parse_message(
    message: dict[str, Any],
    request: ClaudeRequest,
    batch: bool,
    latency_ms: float | None = None,
) -> StepResult:
    """Turn a Messages API answer into a step result; refusals and truncation are explicit."""
    usage_data = message.get("usage") or {}
    model = str(message.get("model") or request.model)
    usage = Usage(
        model=model,
        input_tokens=int(usage_data.get("input_tokens") or 0),
        output_tokens=int(usage_data.get("output_tokens") or 0),
        cache_read_tokens=int(usage_data.get("cache_read_input_tokens") or 0),
        batch=batch,
    )
    stop_reason = message.get("stop_reason")
    result = StepResult(
        step=request.step,
        model=model,
        text=_text(message.get("content")),
        usage=usage,
        stop_reason=stop_reason,
        latency_ms=latency_ms,
    )
    if stop_reason == "refusal":
        details = message.get("stop_details") or {}
        result.status = "refusal"
        result.refusal_category = details.get("category") if isinstance(details, dict) else None
        result.error = "the model declined the request (refusal)"
    elif stop_reason == "max_tokens":
        result.status = "error"
        result.error = "answer truncated: max_tokens reached (raise max_tokens)"
    return result


def error_result(request: ClaudeRequest, message: str, status: str = "error") -> StepResult:
    return StepResult(
        step=request.step,
        model=request.model,
        status="skipped" if status == "skipped" else "error",
        error=message,
    )
