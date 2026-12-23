"""The run: rounds of requests, cache, budget and the three modes (SPEC §7, §7.3, §7.4).

Targets that talk to Claude only build requests. Each round collects the requests of all
active examples and sends them in one way:

* ``batch`` (default) — Message Batches API, half price;
* ``fast`` — regular Messages API calls, full price, only with the ``--fast`` flag;
* ``mock`` — nothing is sent, deterministic answers from the dataset.

A chain or a multi-step entry point gets one round (and its own batches) per step.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anthropic

from telecode_evals import __version__
from telecode_evals.batch import BatchSender, BatchWaitTimeout
from telecode_evals.budget import Budget, BudgetUnknownPrice
from telecode_evals.cache import ResponseCache
from telecode_evals.claude_client import ClaudeUnavailable, HttpClientFactory, make_client
from telecode_evals.compare import check_gates
from telecode_evals.config import ConfigError, LoadedSuite
from telecode_evals.dataset import Item
from telecode_evals.direct import FAST_WARNING, DirectSender
from telecode_evals.metrics import compute
from telecode_evals.pricing import PriceTable
from telecode_evals.records import RunMode, RunRecord, UnitResult
from telecode_evals.scoring import Scoring
from telecode_evals.store import FileRunStore
from telecode_evals.targets import make_target
from telecode_evals.targets.base import (
    ClaudeRequest,
    ClaudeTarget,
    Done,
    Response,
    StepResult,
    Target,
    Usage,
)
from telecode_evals.targets.mock import mock_text
from telecode_evals.templating import TemplateRenderError

MAX_STEPS = 20
Progress = Callable[[str], None]


class RunInterrupted(Exception):
    """Raised inside the run when it must stop early (budget, waiting)."""


@dataclass
class RunOptions:
    mode: RunMode = "batch"
    no_cache: bool = False
    limit: int | None = None
    tags: list[str] = field(default_factory=list)
    label: str | None = None
    store_dir: Path = Path(".tcevals")
    progress: Progress = lambda _msg: None
    http_client_factory: HttpClientFactory | None = None
    fast_wait: object = None  # tests: replace the retry wait of --fast


class ClaudeGateway:
    """Sends Claude requests for targets and judges: cache, budget and mode in one place."""

    def __init__(self, loaded: LoadedSuite, options: RunOptions, prices: PriceTable) -> None:
        run = loaded.suite.run
        self.loaded = loaded
        self.options = options
        self.mode = options.mode
        self.prices = prices
        self.budget = Budget(run.max_cost_usd)
        self.cache = ResponseCache(options.store_dir, enabled=run.cache and not options.no_cache)
        self._client: anthropic.AsyncAnthropic | None = None
        self._batch: BatchSender | None = None
        self._direct: DirectSender | None = None
        self.batch_ids: list[str] = []
        self.wait_s: float | None = None
        self.api_requests = 0

    def _get_client(self) -> anthropic.AsyncAnthropic:
        if self._client is None:
            timeout = float(getattr(self.loaded.suite.target, "timeout_s", 60))
            self._client = make_client(timeout, self.options.http_client_factory)
        return self._client

    def _sender(self) -> BatchSender | DirectSender:
        run = self.loaded.suite.run
        if self.mode == "fast":
            if self._direct is None:
                self._direct = DirectSender(
                    self._get_client(),
                    concurrency=run.concurrency,
                    budget=self.budget,
                    prices=self.prices,
                    cache=self.cache,
                    wait=self.options.fast_wait,
                )
            return self._direct
        if self._batch is None:
            self._batch = BatchSender(
                self._get_client(),
                store_dir=self.options.store_dir,
                suite=self.loaded.suite.name,
                chunk_size=run.batch_chunk_size,
                poll_interval_s=run.poll_interval_s,
                max_wait_h=run.max_wait_h,
                budget=self.budget,
                prices=self.prices,
                cache=self.cache,
                progress=self.options.progress,
            )
        return self._batch

    async def send(
        self,
        requests: list[ClaudeRequest],
        mock: Callable[[ClaudeRequest], str],
    ) -> dict[str, StepResult]:
        """Answers by request key. ``mock`` gives the answer in mock mode."""
        results: dict[str, StepResult] = {}
        to_send: list[ClaudeRequest] = []
        for request in requests:
            key = request.key()
            if key in results:
                continue
            self.api_requests += 1
            if self.mode == "mock":
                results[key] = StepResult(
                    step=request.step, model=request.model, text=mock(request)
                )
                continue
            cached = self.cache.get(key, StepResult)
            if cached is not None:
                cached.cached = True
                cached.step = request.step
                results[key] = cached
                continue
            to_send.append(request)
        if to_send:
            sender = self._sender()
            try:
                sent = await sender.send(to_send)
            finally:
                if isinstance(sender, BatchSender):
                    self.batch_ids = list(dict.fromkeys(self.batch_ids + sender.batch_ids))
                    self.wait_s = sender.wait_s or self.wait_s
            for request in to_send:
                answer = sent.get(request.key())
                if answer is not None:
                    answer.step = request.step
                    results[request.key()] = answer
        return results

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()


@dataclass
class _Unit:
    item: Item
    repeat: int
    previous: list[StepResult] = field(default_factory=list)
    response: Response | None = None


def _git_commit(folder: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=folder,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = out.stdout.strip()
    return commit if out.returncode == 0 and commit else None


def _finish(unit: _Unit, done: Done | None, error: StepResult | None = None) -> Response:
    steps = {r.step: r.text for r in unit.previous}
    usage: list[Usage] = [r.usage for r in unit.previous if r.usage is not None]
    latencies = [r.latency_ms for r in unit.previous]
    if done is not None:
        usage.extend(done.usage)
        if done.latency_ms is not None:
            latencies.append(done.latency_ms)
    latency = (
        sum(x for x in latencies if x is not None)
        if latencies and all(x is not None for x in latencies)
        else None
    )
    response = Response(
        usage=usage,
        latency_ms=latency,
        steps=steps,
        cached=bool(unit.previous) and all(r.cached for r in unit.previous),
    )
    if error is not None:
        response.output = error.text
        response.status = error.status
        response.error = error.error
        response.stop_reason = error.stop_reason
        response.refusal_category = error.refusal_category
        return response
    assert done is not None
    response.output = done.output
    response.status = done.status
    response.error = done.error
    response.cost_usd = done.cost_usd if not unit.previous else None
    if unit.previous:
        response.stop_reason = unit.previous[-1].stop_reason
    return response


class Runner:
    def __init__(self, loaded: LoadedSuite, items: list[Item], options: RunOptions) -> None:
        self.loaded = loaded
        self.options = options
        self.items = self._select(items)
        self.prices = PriceTable.load(loaded.suite.pricing)
        self.gateway = ClaudeGateway(loaded, options, self.prices)
        self.warnings: list[str] = []
        self.baseline: RunRecord | None = None

    def _select(self, items: list[Item]) -> list[Item]:
        selected = items
        if self.options.tags:
            wanted = set(self.options.tags)
            selected = [i for i in selected if wanted & set(i.tags)]
        if self.options.limit is not None:
            selected = selected[: self.options.limit]
        return selected

    async def _claude_units(self, target: ClaudeTarget, units: list[_Unit]) -> None:
        semaphore = asyncio.Semaphore(self.loaded.suite.run.concurrency)

        async def build(unit: _Unit) -> ClaudeRequest | Done:
            async with semaphore:
                try:
                    return await target.build_request(unit.item, unit.repeat, unit.previous)
                except TemplateRenderError as exc:
                    return Done(status="error", error=str(exc))

        active = list(units)
        while active:
            built = await asyncio.gather(*(build(u) for u in active))
            waiting: list[tuple[_Unit, ClaudeRequest]] = []
            for unit, step in zip(active, built, strict=True):
                if isinstance(step, Done):
                    unit.response = _finish(unit, step)
                elif len(unit.previous) >= MAX_STEPS:
                    unit.response = Response(
                        status="error", error=f"more than {MAX_STEPS} steps — stopped"
                    )
                else:
                    waiting.append((unit, step))
            if not waiting:
                break
            if self.options.mode == "mock":
                # mock answers belong to the example, so identical requests are not merged
                answers = {}
                per_unit = [
                    StepResult(step=req.step, model=req.model, text=mock_text(u.item, req.step))
                    for u, req in waiting
                ]
            else:
                per_unit = []
                try:
                    answers = await self.gateway.send([r for _, r in waiting], lambda _request: "")
                except BatchWaitTimeout as exc:
                    for unit, _ in waiting:
                        unit.response = Response(
                            status="skipped", error="waiting for the batch — run again to collect"
                        )
                    raise RunInterrupted(f"wait: {exc}") from exc
            active = []
            for index, (unit, request) in enumerate(waiting):
                answer = per_unit[index] if per_unit else answers.get(request.key())
                if answer is None:  # pragma: no cover - every sent key gets an answer
                    answer = StepResult(
                        step=request.step, model=request.model, status="error", error="no answer"
                    )
                unit.previous.append(answer)
                if answer.status != "ok":
                    unit.response = _finish(unit, None, error=answer)
                else:
                    active.append(unit)

    async def _plain_units(self, target: Target, units: list[_Unit]) -> None:
        semaphore = asyncio.Semaphore(self.loaded.suite.run.concurrency)
        cache = self.gateway.cache
        mode = self.options.mode
        target_type = self.loaded.suite.target.type

        async def one(unit: _Unit) -> None:
            if mode == "mock" and target_type in ("http", "openai_compat"):
                unit.response = Response(output=mock_text(unit.item), cost_usd=0.0)
                return
            material = target.cache_material(unit.item, unit.repeat)
            if material is not None:
                cached = cache.get(material, Response)
                if cached is not None:
                    cached.cached = True
                    unit.response = cached
                    return
            async with semaphore:
                response = await target.invoke(unit.item, unit.repeat)
            if material is not None and response.status == "ok":
                cache.put(material, response)
            unit.response = response

        await asyncio.gather(*(one(u) for u in units))

    async def run(self) -> RunRecord:
        suite = self.loaded.suite
        units = [_Unit(item, r) for item in self.items for r in range(suite.run.repeats)]
        status: str = "complete"
        reason: str | None = None
        if self.options.mode == "fast":
            self.options.progress(FAST_WARNING)
            worst = self._worst_case_hint()
            if worst:
                self.options.progress(worst)
        # Targets that answer themselves (command/python in `answer` mode) may call a model on their
        # own; in mock mode they are told so through TCEVALS_MOCK=1 and should fake the answer.
        previous_mock = os.environ.get("TCEVALS_MOCK")
        if self.options.mode == "mock":
            os.environ["TCEVALS_MOCK"] = "1"
        target = make_target(self.loaded)
        try:
            try:
                if isinstance(target, ClaudeTarget):
                    await self._claude_units(target, units)
                else:
                    await self._plain_units(target, units)
            except RunInterrupted as exc:
                status, reason = "interrupted", str(exc)
            record = self._record(units, status, reason)
            scoring = Scoring(
                self.loaded,
                {item.id: item for item in self.items},
                self.options.mode,
                self.prices,
                self.gateway.send,
                self.options.progress,
            )
            await scoring.run(record.results)
        except BudgetUnknownPrice as exc:
            raise ConfigError(str(exc)) from exc
        except ClaudeUnavailable as exc:
            raise ConfigError(str(exc)) from exc
        finally:
            await self.gateway.close()
            if previous_mock is None:
                os.environ.pop("TCEVALS_MOCK", None)
            else:
                os.environ["TCEVALS_MOCK"] = previous_mock
        record.judge_spent_usd = round(scoring.judge_spent, 8)
        record.spent_usd = round(self.gateway.budget.spent, 8)
        record.batch_ids = self.gateway.batch_ids
        record.api_requests = self.gateway.api_requests
        record.cache_hits = self.gateway.cache.hits
        record.batch_wait_s = self.gateway.wait_s
        record.warnings = sorted(self.prices.warnings) + self.warnings
        if scoring.interrupted and record.status == "complete":
            record.status, record.interrupted_reason = "interrupted", scoring.interrupted
        if self.gateway.budget.exceeded and record.status == "complete":
            record.status = "interrupted"
            record.interrupted_reason = "budget: max_cost_usd reached, the rest was not sent"
        record.metrics = compute(record, self.loaded.suite)
        baseline = FileRunStore(self.options.store_dir).baseline(record.suite)
        self.baseline = baseline
        record.gates = [
            g.model_dump()
            for g in check_gates(
                self.loaded.suite.gates, record.metrics, baseline.metrics if baseline else None
            )
        ]
        return record

    def _worst_case_hint(self) -> str | None:
        target = self.loaded.suite.target
        model = getattr(target, "model", None)
        max_tokens = getattr(target, "max_tokens", None)
        if not model or not max_tokens:
            return None
        count = len(self.items) * self.loaded.suite.run.repeats
        probe = ClaudeRequest(params={"model": model, "max_tokens": max_tokens, "messages": []})
        each = self.prices.estimate(probe, batch=False)
        if each is None:
            return None
        return f"Worst case for {count} requests: about ${each * count:.4f} (output-limited)."

    def _record(self, units: list[_Unit], status: str, reason: str | None) -> RunRecord:
        suite = self.loaded.suite
        created = datetime.now(UTC)
        results: list[UnitResult] = []
        for unit in units:
            response = unit.response or Response(status="skipped", error="not run")
            cost = response.cost_usd
            if cost is None and response.usage:
                cost = self.prices.total(response.usage)
            if self.options.mode == "mock" and cost is None:
                cost = 0.0  # nothing was sent
            results.append(
                UnitResult(
                    item_id=unit.item.id,
                    repeat=unit.repeat,
                    tags=unit.item.tags,
                    input=unit.item.model_dump(mode="json")["input"],
                    expected=unit.item.expected,
                    context=unit.item.context,
                    response=response,
                    cost_usd=cost,
                )
            )
        digest = uuid.uuid4().hex[:7]  # unique even for two runs in the same second
        warnings = sorted(self.prices.warnings) + self.warnings
        return RunRecord(
            id=f"{created.strftime('%Y%m%dT%H%M%SZ')}-{digest}",
            suite=suite.name,
            label=self.options.label,
            created_at=created.isoformat(timespec="microseconds"),
            mode=self.options.mode,
            status="interrupted" if status == "interrupted" else "complete",
            interrupted_reason=reason,
            package_version=__version__,
            git_commit=_git_commit(self.loaded.base_dir),
            config=_public_config(self.loaded.raw),
            batch_ids=self.gateway.batch_ids,
            api_requests=self.gateway.api_requests,
            cache_hits=self.gateway.cache.hits,
            spent_usd=round(self.gateway.budget.spent, 8),
            batch_wait_s=self.gateway.wait_s,
            warnings=warnings,
            results=results,
        )


def _public_config(raw: dict[str, Any]) -> dict[str, Any]:
    """The suite config as stored in a run. It never contains keys (they live in env only)."""
    return raw


async def execute(loaded: LoadedSuite, items: list[Item], options: RunOptions) -> RunRecord:
    return await Runner(loaded, items, options).run()
