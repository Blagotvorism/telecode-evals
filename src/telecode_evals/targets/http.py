"""``http`` target: POST to the user's own system and extract the answer (SPEC §5)."""

from __future__ import annotations

import re
import time
from typing import Any

import httpx

from telecode_evals.config import HttpTarget
from telecode_evals.dataset import Item
from telecode_evals.targets.base import Response, cache_key_for
from telecode_evals.targets.httpcommon import check_status, with_retries
from telecode_evals.templating import TemplateRenderError, item_vars, render_value

_TOKEN = re.compile(r"\.([A-Za-z_][\w-]*)|\[(\d+)\]|\[['\"]([^'\"]+)['\"]\]")


class JsonPathError(ValueError):
    pass


def extract(data: Any, path: str) -> Any:
    """A small JSONPath subset: ``$``, ``$.a.b``, ``$.a[0]``, ``$['key']``."""
    if not path.startswith("$"):
        raise JsonPathError(f"response_path must start with `$`: {path}")
    rest = path[1:]
    position = 0
    value = data
    while position < len(rest):
        match = _TOKEN.match(rest, position)
        if not match:
            raise JsonPathError(f"unsupported response_path: {path}")
        key, index, quoted = match.groups()
        try:
            if index is not None:
                value = value[int(index)]
            else:
                value = value[key if key is not None else quoted]
        except (KeyError, IndexError, TypeError) as exc:
            raise JsonPathError(f"response_path {path}: nothing at `{match.group(0)}`") from exc
        position = match.end()
    return value


class HttpTargetImpl:
    def __init__(self, config: HttpTarget) -> None:
        self.config = config

    def cache_material(self, item: Item, repeat: int) -> str | None:
        return cache_key_for(self.config.model_dump_json() + item.model_dump_json() + f"#{repeat}")

    async def invoke(self, item: Item, repeat: int) -> Response:
        try:
            body = render_value(self.config.body_template, item_vars(item))
        except TemplateRenderError as exc:
            return Response(status="error", error=str(exc))
        started = time.perf_counter()

        async def call() -> httpx.Response:
            async with httpx.AsyncClient(timeout=self.config.timeout_s) as client:
                response = await client.request(
                    self.config.method, self.config.url, json=body, headers=self.config.headers
                )
            check_status(response)
            return response

        try:
            response = await with_retries(call)
            data = response.json()
            output = extract(data, self.config.response_path)
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            return Response(status="error", error=f"http target: {exc}")
        latency = (time.perf_counter() - started) * 1000
        return Response(output=output, latency_ms=latency)
