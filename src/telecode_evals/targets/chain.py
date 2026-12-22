"""``chain`` target: several Claude steps; each step is a separate stage of batches (SPEC §5)."""

from __future__ import annotations

from typing import Any

from telecode_evals.config import ChainStep, ChainTarget, LoadedSuite
from telecode_evals.dataset import Item
from telecode_evals.labels import match_label
from telecode_evals.targets.anthropic import build_params, read_system
from telecode_evals.targets.base import ClaudeRequest, Done, StepResult


class ChainClaudeTarget:
    def __init__(self, config: ChainTarget, loaded: LoadedSuite) -> None:
        self.config = config
        self.steps: list[tuple[str, ChainStep]] = [
            (name, step) for name, step in config.steps.items() if step.enabled
        ]
        self.systems = {name: read_system(step, loaded) for name, step in self.steps}

    def _model(self, step: ChainStep, done: dict[str, StepResult]) -> str:
        route = step.model_by
        if route is None:
            return step.model
        source = done.get(route.from_)
        if source is None:  # the source step is disabled
            return route.default or step.model
        label = match_label(source.text, list(route.map), {}, normalize=True)
        return route.map.get(label) or route.default or step.model

    async def build_request(
        self, item: Item, repeat: int, previous: list[StepResult]
    ) -> ClaudeRequest | Done:
        done = {result.step: result for result in previous}
        for name, step in self.steps:
            if name in done:
                continue
            extra: dict[str, Any] = {
                "steps": {n: {"output": r.text, "model": r.model} for n, r in done.items()}
            }
            params = build_params(
                step, item, self.systems[name], model=self._model(step, done), extra_vars=extra
            )
            return ClaudeRequest(params=params, step=name, repeat=repeat)
        return Done(output=previous[-1].text if previous else "")
