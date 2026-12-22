from __future__ import annotations

from telecode_evals.config import PiiScorer
from telecode_evals.dataset import Item
from telecode_evals.pii import find_pii
from telecode_evals.records import Score
from telecode_evals.scorers.base import answer_value, as_text, passed
from telecode_evals.targets.base import Response


class PiiCheck:
    def __init__(self, config: PiiScorer) -> None:
        self.name = config.name or config.type
        self.step = config.step

    def score(self, item: Item, response: Response) -> Score:
        found = find_pii(as_text(answer_value(response, self.step)))
        return passed(not found, found=found)
