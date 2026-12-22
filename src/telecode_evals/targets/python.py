"""``python`` target: ``package.module:function`` (SPEC §5).

The function gets the example (and, if it takes a second argument, the list of earlier step
results). It returns an answer, a :class:`Response`, or ``{"anthropic_request": {...}}`` —
then the request is sent by the engine in a batch (or with ``--fast``).
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import sys
import time
from collections.abc import Callable
from typing import Any

from telecode_evals.config import LoadedSuite, PythonTarget
from telecode_evals.dataset import Item
from telecode_evals.targets.base import (
    ClaudeRequest,
    Done,
    RequestError,
    Response,
    StepResult,
    validate_request_params,
)
from telecode_evals.targets.usage import parse_usage


def load_function(path: str, base_dir: str) -> Callable[..., Any]:
    module_name, func_name = path.split(":", 1)
    if base_dir not in sys.path:
        sys.path.insert(0, base_dir)
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise RequestError(f"python target: cannot import `{module_name}`: {exc}") from exc
    func = getattr(module, func_name, None)
    if not callable(func):
        raise RequestError(f"python target: `{path}` is not a function")
    return func  # type: ignore[no-any-return]


class PythonTargetImpl:
    def __init__(self, config: PythonTarget, loaded: LoadedSuite) -> None:
        self.config = config
        self.func = load_function(config.function, str(loaded.base_dir))
        params = inspect.signature(self.func).parameters
        self.wants_previous = len(params) >= 2

    async def _call(self, item: Item, previous: list[StepResult]) -> Any:
        args: list[Any] = [item]
        if self.wants_previous:
            args.append(previous)
        if inspect.iscoroutinefunction(self.func):
            return await asyncio.wait_for(self.func(*args), timeout=self.config.timeout_s)
        return await asyncio.wait_for(
            asyncio.to_thread(self.func, *args), timeout=self.config.timeout_s
        )

    async def build_request(
        self, item: Item, repeat: int, previous: list[StepResult]
    ) -> ClaudeRequest | Done:
        if previous and not self.wants_previous:
            # a one-argument function builds a single request: its answer is the output
            return Done(output=previous[-1].text)
        started = time.perf_counter()
        try:
            result = await self._call(item, previous)
        except TimeoutError:
            return Done(
                status="error", error=f"python target: timed out ({self.config.timeout_s:g} s)"
            )
        except Exception as exc:  # a user function may raise anything
            return Done(status="error", error=f"python target: {type(exc).__name__}: {exc}")
        latency = (time.perf_counter() - started) * 1000 if not previous else None
        if isinstance(result, Response):
            return Done(
                output=result.output,
                usage=result.usage,
                cost_usd=result.cost_usd,
                latency_ms=result.latency_ms if result.latency_ms is not None else latency,
                status=result.status if result.status != "refusal" else "error",
                error=result.error,
            )
        if isinstance(result, dict) and "anthropic_request" in result:
            try:
                params = validate_request_params(result["anthropic_request"], "python target")
            except RequestError as exc:
                return Done(status="error", error=str(exc))
            step = str(result.get("step") or f"step{len(previous) + 1}")
            return ClaudeRequest(params=params, step=step, repeat=repeat)
        if isinstance(result, dict) and "output" in result:
            return Done(output=result["output"], usage=parse_usage(result), latency_ms=latency)
        if previous and result is None:
            return Done(output=previous[-1].text)
        return Done(output=result, latency_ms=latency)
