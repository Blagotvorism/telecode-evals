"""Fast run (``--fast``): the same Claude requests as regular Messages API calls (SPEC §7.4).

Answers arrive at once but cost the full price (twice the batch price). Enabled only by the
``--fast`` flag of a single ``tcevals run``; never from the config or ``--set``. In CI only a
manual run of ``evals.yml`` passes it, when its "Skip the queue" box is ticked.
"""

from __future__ import annotations

import asyncio
import time

import anthropic
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from telecode_evals.budget import Budget
from telecode_evals.cache import ResponseCache
from telecode_evals.claude_client import error_result, parse_message
from telecode_evals.pricing import PriceTable
from telecode_evals.targets.base import ClaudeRequest, StepResult

ATTEMPTS = 4
FAST_WARNING = "Fast run: regular API calls at the full price (twice the batch price)."


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, anthropic.APIConnectionError):  # includes timeouts
        return True
    if isinstance(exc, anthropic.APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    return False


_exponential = wait_exponential(multiplier=0.5, max=30)


def _wait(state: RetryCallState) -> float:
    """Honour ``retry-after`` when the API sends it, else exponential backoff."""
    outcome = state.outcome
    exc = outcome.exception() if outcome is not None else None
    if isinstance(exc, anthropic.APIStatusError):
        header = exc.response.headers.get("retry-after")
        if header:
            try:
                return min(float(header), 60.0)
            except ValueError:
                pass
    return float(_exponential(state))


class DirectSender:
    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        *,
        concurrency: int,
        budget: Budget,
        prices: PriceTable,
        cache: ResponseCache,
        wait: object = None,
    ) -> None:
        self.client = client
        self.semaphore = asyncio.Semaphore(concurrency)
        self.budget = budget
        self.prices = prices
        self.cache = cache
        self.wait = wait if wait is not None else _wait

    async def _one(self, request: ClaudeRequest) -> StepResult:
        estimate = self.prices.estimate(request, batch=False)
        if not self.budget.try_reserve(estimate, request.model):
            self.budget.mark_exceeded()
            return error_result(
                request, "not sent: the run budget (max_cost_usd) is used up", "skipped"
            )
        actual: float | None = None
        try:
            async with self.semaphore:
                started = time.perf_counter()
                async for attempt in AsyncRetrying(
                    retry=retry_if_exception(_retryable),
                    stop=stop_after_attempt(ATTEMPTS),
                    wait=self.wait,  # type: ignore[arg-type]
                    reraise=True,
                ):
                    with attempt:
                        message = await self.client.messages.create(**request.params)
                latency = (time.perf_counter() - started) * 1000
            result = parse_message(
                message.model_dump(mode="json"), request, batch=False, latency_ms=latency
            )
            if result.usage is not None:
                actual = self.prices.cost(result.usage)
            if result.status in ("ok", "refusal"):
                self.cache.put(request.key(), result)
            return result
        except anthropic.APIStatusError as exc:
            return error_result(request, f"API error {exc.status_code}: {exc.message}")
        except anthropic.APIConnectionError as exc:
            return error_result(request, f"API connection error: {exc}")
        finally:
            self.budget.settle(estimate, actual)

    async def send(self, requests: list[ClaudeRequest]) -> dict[str, StepResult]:
        unique: dict[str, ClaudeRequest] = {}
        for request in requests:
            unique.setdefault(request.key(), request)
        answers = await asyncio.gather(*(self._one(r) for r in unique.values()))
        return dict(zip(unique, answers, strict=True))
