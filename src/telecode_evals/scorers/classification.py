from __future__ import annotations

from telecode_evals.config import ClassificationScorer
from telecode_evals.dataset import Item
from telecode_evals.labels import match_label
from telecode_evals.records import Score
from telecode_evals.scorers.base import answer_value, as_text
from telecode_evals.targets.base import Response


class Classification:
    def __init__(self, config: ClassificationScorer) -> None:
        self.config = config
        self.name = config.name or config.type
        self.step = config.step

    def label(self, text: str) -> str:
        c = self.config
        return match_label(text, c.labels, c.aliases, c.normalize)

    def score(self, item: Item, response: Response) -> Score:
        if item.expected is None:
            return Score(error="no `expected` label in the example")
        expected = self.label(as_text(item.expected))
        predicted = self.label(as_text(answer_value(response, self.step)))
        critical = bool(
            self.config.critical
            and expected == self.config.critical.expected
            and predicted == self.config.critical.predicted
        )
        ok = predicted == expected
        return Score(
            value=1.0 if ok else 0.0,
            passed=ok,
            details={"expected": expected, "predicted": predicted, "critical": critical},
        )
