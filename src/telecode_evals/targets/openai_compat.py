"""``openai_compat`` target: any OpenAI-compatible chat completions API (SPEC §5).

Regular calls (batching for other providers is outside v0.1, SPEC §11).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import httpx

from telecode_evals.config import LoadedSuite, OpenAICompatTarget
from telecode_evals.dataset import Item
from telecode_evals.targets.base import Response, Usage, cache_key_for
from telecode_evals.targets.httpcommon import check_status, with_retries
from telecode_evals.templating import TemplateRenderError, item_vars, render


class OpenAICompatTargetImpl:
    def __init__(self, config: OpenAICompatTarget, loaded: LoadedSuite) -> None:
        self.config = config
        self.system = config.system or ""
        if config.system_file:
            text = Path(loaded.resolve(config.system_file)).read_text(encoding="utf-8")
            self.system = f"{self.system}\n\n{text}" if self.system else text

    def cache_material(self, item: Item, repeat: int) -> str | None:
        return cache_key_for(
            self.config.model_dump_json() + self.system + item.model_dump_json() + f"#{repeat}"
        )

    def _messages(self, item: Item) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        system = self.system
        if isinstance(item.input, list):
            if item.context is not None:
                system = f"{system}\n\nContext:\n{item.context_text()}".strip()
            if system:
                messages.append({"role": "system", "content": system})
            messages.extend({"role": m.role, "content": m.content} for m in item.input)
            return messages
        if system:
            messages.append({"role": "system", "content": system})
        messages.append(
            {"role": "user", "content": render(self.config.prompt_template, item_vars(item))}
        )
        return messages

    async def invoke(self, item: Item, repeat: int) -> Response:
        key = os.environ.get(self.config.api_key_env)
        if not key:
            return Response(
                status="error",
                error=f"openai_compat: environment variable {self.config.api_key_env} is not set",
            )
        try:
            messages = self._messages(item)
        except TemplateRenderError as exc:
            return Response(status="error", error=str(exc))
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": self.config.max_tokens,
        }
        if self.config.temperature is not None:
            body["temperature"] = self.config.temperature
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        started = time.perf_counter()

        async def call() -> httpx.Response:
            async with httpx.AsyncClient(timeout=self.config.timeout_s) as client:
                response = await client.post(
                    url, json=body, headers={"Authorization": f"Bearer {key}"}
                )
            check_status(response)
            return response

        try:
            response = await with_retries(call)
            data = response.json()
            text = data["choices"][0]["message"]["content"] or ""
        except (httpx.HTTPError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
            return Response(status="error", error=f"openai_compat: {exc}")
        usage_data = data.get("usage") or {}
        usage = (
            [
                Usage(
                    model=str(data.get("model") or self.config.model),
                    input_tokens=int(usage_data.get("prompt_tokens") or 0),
                    output_tokens=int(usage_data.get("completion_tokens") or 0),
                )
            ]
            if usage_data
            else []
        )
        return Response(
            output=text,
            usage=usage,
            latency_ms=(time.perf_counter() - started) * 1000,
            stop_reason=(data["choices"][0].get("finish_reason")),
        )
