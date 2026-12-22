from __future__ import annotations

from telecode_evals.config import ContainsScorer
from telecode_evals.dataset import Item
from telecode_evals.records import Score
from telecode_evals.scorers.base import answer_value, as_text, passed
from telecode_evals.targets.base import Response


class Contains:
    def __init__(self, config: ContainsScorer) -> None:
        self.config = config
        self.name = config.name or config.type
        self.step = config.step

    def score(self, item: Item, response: Response) -> Score:
        values = self.config.values
        if values is None:
            expected = item.expected
            if isinstance(expected, str):
                values = [expected]
            elif isinstance(expected, list) and all(isinstance(v, str) for v in expected):
                values = list(expected)
            else:
                return Score(error="no substrings: set `values` or a string/list `expected`")
        text = as_text(answer_value(response, self.step))
        if not self.config.case_sensitive:
            text = text.casefold()
            values = [v.casefold() for v in values]
        found = [v for v in values if v in text]
        ok = len(found) == len(values) if self.config.mode == "all" else bool(found)
        missing = [v for v in values if v not in found]
        return passed(ok, missing=missing)
