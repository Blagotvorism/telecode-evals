"""Applying the scorers to a run (SPEC §6). Judges run as a second stage after the target."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from typing import Any

import httpx

from telecode_evals.batch import BatchWaitTimeout
from telecode_evals.config import (
    ClassificationScorer,
    CommandScorer,
    ContainsScorer,
    ExactScorer,
    GroundedScorer,
    JsonSchemaScorer,
    JudgeScorer,
    LoadedSuite,
    NumericScorer,
    PiiScorer,
    RankingScorer,
    RegexScorer,
)
from telecode_evals.dataset import Item
from telecode_evals.pricing import PriceTable
from telecode_evals.records import RunMode, Score, UnitResult
from telecode_evals.scorers.base import LocalScorer
from telecode_evals.scorers.classification import Classification
from telecode_evals.scorers.command import CommandCheck
from telecode_evals.scorers.contains import Contains
from telecode_evals.scorers.exact import Exact
from telecode_evals.scorers.json_schema import JsonSchema
from telecode_evals.scorers.judge import SYSTEM, JudgeVerdictError, ModelJudge, parse_verdict
from telecode_evals.scorers.numeric import Numeric
from telecode_evals.scorers.pii import PiiCheck
from telecode_evals.scorers.ranking import Ranking
from telecode_evals.scorers.regex import Regex
from telecode_evals.targets.base import ClaudeRequest, StepResult
from telecode_evals.targets.httpcommon import check_status, with_retries

AnyScorer = LocalScorer | CommandCheck | ModelJudge
Sender = Callable[..., Any]


def build_scorers(loaded: LoadedSuite) -> list[AnyScorer]:
    scorers: list[AnyScorer] = []
    for config in loaded.suite.active_scorers:
        if isinstance(config, ExactScorer):
            scorers.append(Exact(config))
        elif isinstance(config, ContainsScorer):
            scorers.append(Contains(config))
        elif isinstance(config, RegexScorer):
            scorers.append(Regex(config))
        elif isinstance(config, JsonSchemaScorer):
            scorers.append(JsonSchema(config, loaded))
        elif isinstance(config, NumericScorer):
            scorers.append(Numeric(config))
        elif isinstance(config, ClassificationScorer):
            scorers.append(Classification(config))
        elif isinstance(config, RankingScorer):
            scorers.append(Ranking(config))
        elif isinstance(config, PiiScorer):
            scorers.append(PiiCheck(config))
        elif isinstance(config, CommandScorer):
            scorers.append(CommandCheck(config, loaded))
        else:
            assert isinstance(config, JudgeScorer | GroundedScorer)
            scorers.append(ModelJudge(config))
    return scorers


class Scoring:
    """Fills ``UnitResult.scores``; returns the judges' real spend and an interruption reason."""

    def __init__(
        self,
        loaded: LoadedSuite,
        items: dict[str, Item],
        mode: RunMode,
        prices: PriceTable,
        send: Sender | None,
        progress: Callable[[str], None] = lambda _m: None,
    ) -> None:
        self.loaded = loaded
        self.items = items
        self.mode = mode
        self.prices = prices
        self.send = send
        self.progress = progress
        self.scorers = build_scorers(loaded)
        self.judge_spent = 0.0
        self.interrupted: str | None = None

    async def run(self, results: list[UnitResult]) -> None:
        semaphore = asyncio.Semaphore(self.loaded.suite.run.concurrency)
        for scorer in self.scorers:
            pending: list[UnitResult] = []
            for unit in results:
                response = unit.response
                if response.status != "ok":
                    unit.scores[scorer.name] = Score(error=f"no answer ({response.status})")
                elif isinstance(scorer, ModelJudge | CommandCheck):
                    pending.append(unit)
                else:
                    unit.scores[scorer.name] = scorer.score(self.items[unit.item_id], response)
            if isinstance(scorer, CommandCheck):
                await self._commands(scorer, pending, semaphore)
            elif isinstance(scorer, ModelJudge):
                await self._judge(scorer, pending, semaphore)

    async def _commands(
        self, scorer: CommandCheck, units: list[UnitResult], semaphore: asyncio.Semaphore
    ) -> None:
        async def one(unit: UnitResult) -> None:
            async with semaphore:
                unit.scores[scorer.name] = await scorer.score_async(
                    self.items[unit.item_id], unit.response
                )

        await asyncio.gather(*(one(u) for u in units))

    async def _judge(
        self, judge: ModelJudge, units: list[UnitResult], semaphore: asyncio.Semaphore
    ) -> None:
        prompts: dict[int, str] = {}
        for index, unit in enumerate(units):
            prompt = judge.prompt(self.items[unit.item_id], unit.response)
            if prompt is None:
                unit.scores[judge.name] = Score(
                    error="no `context` in the example to check against"
                )
            else:
                prompts[index] = prompt
        if not prompts:
            return
        if self.mode == "mock" or judge.config.provider == "mock":
            for index in prompts:
                unit = units[index]
                unit.scores[judge.name] = judge.mock_verdict(
                    self.items[unit.item_id], unit.response
                )
            return
        if judge.config.provider == "openai_compat":
            await self._judge_openai(judge, units, prompts, semaphore)
            return
        await self._judge_claude(judge, units, prompts)

    async def _judge_claude(
        self, judge: ModelJudge, units: list[UnitResult], prompts: dict[int, str]
    ) -> None:
        assert self.send is not None
        remaining = dict(prompts)
        for attempt in (0, 1):
            requests = {i: judge.build_request(p, attempt) for i, p in remaining.items()}
            self.progress(f"judge `{judge.name}`: {len(requests)} requests")
            try:
                answers: dict[str, StepResult] = await self.send(
                    list(requests.values()), lambda _r: ""
                )
            except BatchWaitTimeout as exc:
                for index in remaining:
                    units[index].scores[judge.name] = Score(
                        error="waiting for the judge batch — run again to collect"
                    )
                self.interrupted = f"wait (judge `{judge.name}`): {exc}"
                return
            retry: dict[int, str] = {}
            for index, request in requests.items():
                answer = answers.get(request.key())
                score, invalid = self._verdict(answer, request)
                if invalid and attempt == 0:
                    retry[index] = remaining[index]
                else:
                    units[index].scores[judge.name] = score
            if not retry:
                return
            remaining = retry

    def _verdict(self, answer: StepResult | None, request: ClaudeRequest) -> tuple[Score, bool]:
        """(score, worth a retry)."""
        if answer is None or answer.status != "ok":
            reason = answer.error if answer else "no answer"
            retry = answer is not None and answer.status == "error"
            return Score(error=f"judge failed: {reason}"), retry
        cost = self.prices.cost(answer.usage) if answer.usage else None
        if cost is not None and not answer.cached:
            self.judge_spent += cost
        try:
            verdict, value, reason = parse_verdict(answer.text)
        except JudgeVerdictError as exc:
            return Score(error=f"judge: {exc}"), True
        details = {"reason": reason, "judge_model": request.model, "judge_cost_usd": cost}
        return Score(value=value, passed=verdict, details=details), False

    async def _judge_openai(
        self,
        judge: ModelJudge,
        units: list[UnitResult],
        prompts: dict[int, str],
        semaphore: asyncio.Semaphore,
    ) -> None:
        config = judge.config
        key = os.environ.get(config.api_key_env)
        if not key or not config.base_url:
            for index in prompts:
                units[index].scores[judge.name] = Score(
                    error=f"judge: set base_url and the {config.api_key_env} variable"
                )
            return
        url = config.base_url.rstrip("/") + "/chat/completions"

        async def one(index: int, prompt: str) -> None:
            body = {
                "model": config.model,
                "max_tokens": config.max_tokens,
                "messages": [
                    {"role": "system", "content": SYSTEM + " JSON keys: pass, score, reason."},
                    {"role": "user", "content": prompt},
                ],
            }
            score = Score(error="judge: no answer")
            for _attempt in (0, 1):

                async def call() -> httpx.Response:
                    async with httpx.AsyncClient(timeout=60) as client:
                        response = await client.post(
                            url, json=body, headers={"Authorization": f"Bearer {key}"}
                        )
                    check_status(response)
                    return response

                try:
                    async with semaphore:
                        data = (await with_retries(call)).json()
                    verdict, value, reason = parse_verdict(
                        data["choices"][0]["message"]["content"] or ""
                    )
                except JudgeVerdictError as exc:
                    score = Score(error=f"judge: {exc}")
                    continue
                except (httpx.HTTPError, RuntimeError, ValueError, KeyError, IndexError) as exc:
                    score = Score(error=f"judge failed: {exc}")
                    break
                score = Score(
                    value=value,
                    passed=verdict,
                    details={"reason": reason, "judge_model": config.model},
                )
                break
            units[index].scores[judge.name] = score

        await asyncio.gather(*(one(i, p) for i, p in prompts.items()))
