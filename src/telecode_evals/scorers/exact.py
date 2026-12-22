from __future__ import annotations

from typing import Any

from telecode_evals.config import ExactScorer
from telecode_evals.dataset import Item
from telecode_evals.records import Score
from telecode_evals.scorers.base import answer_value, as_json, as_text, passed
from telecode_evals.targets.base import Response


class Exact:
    def __init__(self, config: ExactScorer) -> None:
        self.config = config
        self.name = config.name or config.type
        self.step = config.step

    def _prepare(self, text: str) -> str:
        if self.config.strip:
            text = text.strip()
        return text if self.config.case_sensitive else text.casefold()

    def score(self, item: Item, response: Response) -> Score:
        if item.expected is None:
            return Score(error="no `expected` in the example")
        answer: Any = answer_value(response, self.step)
        if isinstance(item.expected, dict | list):
            try:
                return passed(as_json(answer) == item.expected)
            except ValueError:
                return passed(False, reason="answer is not JSON")
        ok = self._prepare(as_text(answer)) == self._prepare(as_text(item.expected))
        return passed(ok)
