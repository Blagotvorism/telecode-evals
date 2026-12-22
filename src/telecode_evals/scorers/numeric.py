from __future__ import annotations

import math
import re

from telecode_evals.config import NumericScorer
from telecode_evals.dataset import Item
from telecode_evals.records import Score
from telecode_evals.scorers.base import answer_value, as_text, passed
from telecode_evals.targets.base import Response

_NUMBER = re.compile(r"[-+]?\d[\d\s]*(?:[.,]\d+)?(?:[eE][-+]?\d+)?")


def parse_number(text: str) -> float | None:
    match = _NUMBER.search(text)
    if not match:
        return None
    raw = match.group(0).replace(" ", "").replace(",", ".")
    try:
        return float(raw)
    except ValueError:  # pragma: no cover - the regex only matches numbers
        return None


class Numeric:
    def __init__(self, config: NumericScorer) -> None:
        self.config = config
        self.name = config.name or config.type
        self.step = config.step

    def score(self, item: Item, response: Response) -> Score:
        try:
            expected = float(item.expected)
        except (TypeError, ValueError):
            return Score(error="`expected` must be a number")
        value = answer_value(response, self.step)
        got = float(value) if isinstance(value, int | float) else parse_number(as_text(value))
        if got is None:
            return passed(False, reason="no number in the answer")
        ok = math.isclose(
            got, expected, rel_tol=self.config.rel_tol or 0.0, abs_tol=self.config.abs_tol or 0.0
        )
        return passed(ok, got=got, expected=expected)
