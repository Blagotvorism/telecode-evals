"""``anthropic`` target: builds one Messages API request per example (SPEC §5).

The request is sent by the engine — in Message Batches by default, or as a regular call
with ``--fast``. This module never talks to the API itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from telecode_evals.config import AnthropicParams, AnthropicTarget, LoadedSuite
from telecode_evals.dataset import Item
from telecode_evals.targets.base import ClaudeRequest, Done, StepResult
from telecode_evals.templating import item_vars, render


def read_system(params: AnthropicParams, loaded: LoadedSuite) -> str | None:
    """Inline ``system`` and the contents (not the path) of ``system_file``."""
    parts: list[str] = []
    if params.system:
        parts.append(params.system)
    if params.system_file:
        parts.append(Path(loaded.resolve(params.system_file)).read_text(encoding="utf-8"))
    return "\n\n".join(parts) if parts else None


def build_params(
    params: AnthropicParams,
    item: Item,
    system: str | None,
    model: str | None = None,
    extra_vars: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Messages API parameters. Never contains sampling parameters or a prefill."""
    variables = item_vars(item, extra_vars)
    messages: list[dict[str, Any]]
    if isinstance(item.input, list):
        messages = [{"role": m.role, "content": m.content} for m in item.input]
        if item.context is not None:
            context = item.context_text()
            system = f"{system}\n\nContext:\n{context}" if system else f"Context:\n{context}"
    else:
        messages = [{"role": "user", "content": render(params.prompt_template, variables)}]
    request: dict[str, Any] = {
        "model": model or params.model,
        "max_tokens": params.max_tokens,
        "messages": messages,
    }
    if system:
        request["system"] = system
    if params.effort:
        request["output_config"] = {"effort": params.effort}
    if params.thinking is not None:
        request["thinking"] = params.thinking
    return request


class AnthropicClaudeTarget:
    """One request per example."""

    def __init__(self, config: AnthropicTarget, loaded: LoadedSuite) -> None:
        self.config = config
        self.system = read_system(config, loaded)

    async def build_request(
        self, item: Item, repeat: int, previous: list[StepResult]
    ) -> ClaudeRequest | Done:
        if previous:
            return Done(output=previous[-1].text)
        params = build_params(self.config, item, self.system)
        return ClaudeRequest(params=params, step="main", repeat=repeat)
