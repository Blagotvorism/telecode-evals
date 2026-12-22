"""Message Batches API: the default way to send Claude requests (SPEC §7.3).

* Requests are sent in chunks of ``batch_chunk_size``; the worst-case cost of a chunk is
  reserved before it is created, so the budget is never exceeded.
* The batch id and the ``custom_id -> request`` map are written to
  ``.tcevals/batches/<suite>/`` right after creation. A later run with the same requests
  collects these batches instead of paying again.
* ``errored`` (other than invalid requests) and ``expired`` requests are retried once.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anthropic
from pydantic import BaseModel

from telecode_evals.budget import Budget
from telecode_evals.cache import ResponseCache
from telecode_evals.claude_client import error_result, parse_message
from telecode_evals.pricing import PriceTable
from telecode_evals.targets.base import ClaudeRequest, StepResult

Progress = Callable[[str], None]

MAX_ATTEMPTS = 2


class BatchWaitTimeout(RuntimeError):
    """``max_wait_h`` passed; the batches stay at Anthropic and can be collected later."""

    def __init__(self, batch_ids: list[str]) -> None:
        super().__init__(
            "batches are not ready yet: "
            + ", ".join(batch_ids)
            + " — run the same command again later to collect them"
        )
        self.batch_ids = batch_ids


class PendingRequest(BaseModel):
    key: str
    model: str
    step: str


class BatchState(BaseModel):
    batch_id: str
    suite: str
    created_at: str
    reserved_usd: float | None = None
    requests: dict[str, PendingRequest]  # custom_id -> request


def state_dir(store_dir: Path, suite: str) -> Path:
    return store_dir / "batches" / suite


def list_states(store_dir: Path, suite: str | None = None) -> list[tuple[Path, BatchState]]:
    root = store_dir / "batches"
    folders = [root / suite] if suite else sorted(p for p in root.glob("*") if p.is_dir())
    states: list[tuple[Path, BatchState]] = []
    for folder in folders:
        for path in sorted(folder.glob("*.json")):
            try:
                states.append(
                    (path, BatchState.model_validate_json(path.read_text(encoding="utf-8")))
                )
            except ValueError:
                continue
    return states


def _write_state(path: Path, state: BatchState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(state.model_dump_json(indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        result = dump(mode="json")
        if isinstance(result, dict):
            return result
    return {}


def _inner_error(result: dict[str, Any]) -> dict[str, Any]:
    error = result.get("error")
    if not isinstance(error, dict):
        return {}
    inner = error.get("error")
    return inner if isinstance(inner, dict) else error


def _error_type(result: dict[str, Any]) -> str:
    return str(_inner_error(result).get("type") or "")


def _error_message(result: dict[str, Any]) -> str:
    inner = _inner_error(result)
    return str(inner.get("message") or inner.get("type") or "request failed")


class BatchSender:
    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        *,
        store_dir: Path,
        suite: str,
        chunk_size: int,
        poll_interval_s: float,
        max_wait_h: float,
        budget: Budget,
        prices: PriceTable,
        cache: ResponseCache,
        progress: Progress = lambda _msg: None,
    ) -> None:
        self.client = client
        self.store_dir = store_dir
        self.suite = suite
        self.chunk_size = chunk_size
        self.poll_interval_s = poll_interval_s
        self.max_wait_s = max_wait_h * 3600
        self.budget = budget
        self.prices = prices
        self.cache = cache
        self.progress = progress
        self.batch_ids: list[str] = []
        self.wait_s = 0.0
        self._counter = 0

    # -- public ------------------------------------------------------------------------

    async def send(self, requests: list[ClaudeRequest]) -> dict[str, StepResult]:
        by_key: dict[str, ClaudeRequest] = {}
        for request in requests:
            by_key.setdefault(request.key(), request)
        results: dict[str, StepResult] = {}
        await self._adopt_pending(by_key, results)
        attempts: dict[str, int] = {}
        pending = [key for key in by_key if key not in results]
        deadline = time.monotonic() + self.max_wait_s
        while pending:
            created: list[tuple[Path, BatchState]] = []
            queue = list(pending)
            while queue:
                chunk = queue[: self.chunk_size]
                estimate = self._estimate([by_key[k] for k in chunk])
                if not self.budget.try_reserve(estimate, by_key[chunk[0]].model):
                    break
                state_path, state = await self._create([by_key[k] for k in chunk], estimate)
                created.append((state_path, state))
                queue = queue[len(chunk) :]
            if not created:
                self.budget.mark_exceeded()
                for key in queue:
                    results[key] = error_result(
                        by_key[key], "not sent: the run budget (max_cost_usd) is used up", "skipped"
                    )
                break
            retry: list[str] = []
            collected = await asyncio.gather(
                *(self._collect(path, state, deadline) for path, state in created)
            )
            for outcome in collected:
                for key, (result, retryable) in outcome.items():
                    if retryable and attempts.get(key, 1) < MAX_ATTEMPTS and key in by_key:
                        attempts[key] = attempts.get(key, 1) + 1
                        retry.append(key)
                    elif key in by_key:
                        results[key] = result
            pending = retry + queue
        return results

    # -- internals ------------------------------------------------------------------------

    def _estimate(self, requests: list[ClaudeRequest]) -> float | None:
        total = 0.0
        for request in requests:
            value = self.prices.estimate(request, batch=True)
            if value is None:
                return None
            total += value
        return total

    async def _create(
        self, requests: list[ClaudeRequest], reserved: float | None
    ) -> tuple[Path, BatchState]:
        mapping: dict[str, PendingRequest] = {}
        payload: list[dict[str, Any]] = []
        for request in requests:
            custom_id = f"r{self._counter}"
            self._counter += 1
            mapping[custom_id] = PendingRequest(
                key=request.key(), model=request.model, step=request.step
            )
            payload.append({"custom_id": custom_id, "params": request.params})
        batch = await self.client.messages.batches.create(requests=payload)  # type: ignore[arg-type]
        batch_id = str(batch.id)
        self.batch_ids.append(batch_id)
        state = BatchState(
            batch_id=batch_id,
            suite=self.suite,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            reserved_usd=reserved,
            requests=mapping,
        )
        path = state_dir(self.store_dir, self.suite) / f"{batch_id}.json"
        _write_state(path, state)
        self.progress(f"batch {batch_id}: {len(requests)} requests sent")
        return path, state

    async def _adopt_pending(
        self, wanted: dict[str, ClaudeRequest], results: dict[str, StepResult]
    ) -> None:
        for path, state in list_states(self.store_dir, self.suite):
            if not any(p.key in wanted for p in state.requests.values()):
                continue
            self.progress(f"batch {state.batch_id}: collecting a batch from an earlier run")
            self.batch_ids.append(state.batch_id)
            if self.budget.limit is not None and state.reserved_usd:
                # a reservation made by an earlier process: hold it until the batch is settled
                self.budget.reserved += state.reserved_usd
            outcome = await self._collect(path, state, time.monotonic() + self.max_wait_s)
            for key, (result, _retryable) in outcome.items():
                if key in wanted and not _retryable:
                    results[key] = result

    async def _wait(self, batch_id: str, deadline: float) -> None:
        started = time.monotonic()
        while True:
            batch = await self.client.messages.batches.retrieve(batch_id)
            status = str(batch.processing_status)
            if status == "ended":
                self.wait_s = max(self.wait_s, time.monotonic() - started)
                return
            counts = _as_dict(batch.request_counts)
            done = sum(
                int(counts.get(k) or 0) for k in ("succeeded", "errored", "canceled", "expired")
            )
            total = done + int(counts.get("processing") or 0)
            self.progress(f"batch {batch_id}: {done}/{total} ready, waiting…")
            if time.monotonic() >= deadline:
                raise BatchWaitTimeout([batch_id])
            await asyncio.sleep(self.poll_interval_s)

    async def _collect(
        self, path: Path, state: BatchState, deadline: float
    ) -> dict[str, tuple[StepResult, bool]]:
        """Wait for a batch and map its results; ``bool`` = worth one more try."""
        await self._wait(state.batch_id, deadline)
        outcome: dict[str, tuple[StepResult, bool]] = {}
        actual = 0.0
        decoder = await self.client.messages.batches.results(state.batch_id)
        async for entry in decoder:
            data = _as_dict(entry)
            custom_id = str(data.get("custom_id"))
            pending = state.requests.get(custom_id)
            if pending is None:
                continue
            request = ClaudeRequest(params={"model": pending.model}, step=pending.step)
            result = data.get("result") or {}
            kind = result.get("type")
            if kind == "succeeded":
                step_result = parse_message(_as_dict(result.get("message")), request, batch=True)
                if step_result.usage is not None:
                    actual += self.prices.cost(step_result.usage) or 0.0
                if step_result.status in ("ok", "refusal"):
                    self.cache.put(pending.key, step_result)
                outcome[pending.key] = (step_result, False)
            elif kind == "errored":
                retryable = _error_type(result) != "invalid_request_error"
                message = f"batch request failed: {_error_message(result)}"
                outcome[pending.key] = (error_result(request, message), retryable)
            elif kind == "expired":
                outcome[pending.key] = (error_result(request, "batch request expired"), True)
            else:
                outcome[pending.key] = (error_result(request, "batch request was canceled"), False)
        for custom_id, pending in state.requests.items():
            if pending.key not in outcome:
                request = ClaudeRequest(params={"model": pending.model}, step=pending.step)
                outcome[pending.key] = (
                    error_result(request, f"no result for {custom_id} in the batch"),
                    True,
                )
        self.budget.settle(state.reserved_usd, actual)
        path.unlink(missing_ok=True)
        ready = sum(1 for r, _ in outcome.values() if r.status == "ok")
        self.progress(f"batch {state.batch_id}: done, {ready}/{len(outcome)} answers")
        return outcome


async def cancel_batch(client: anthropic.AsyncAnthropic, store_dir: Path, batch_id: str) -> bool:
    """Cancel a batch at Anthropic and forget its local state. Returns True if found locally."""
    await client.messages.batches.cancel(batch_id)
    found = False
    for path, state in list_states(store_dir):
        if state.batch_id == batch_id:
            path.unlink(missing_ok=True)
            found = True
    return found


def describe_states(store_dir: Path, suite: str | None = None) -> list[dict[str, Any]]:
    return [
        {
            "batch_id": state.batch_id,
            "suite": state.suite,
            "created_at": state.created_at,
            "requests": len(state.requests),
        }
        for _, state in list_states(store_dir, suite)
    ]
