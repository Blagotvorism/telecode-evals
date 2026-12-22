from __future__ import annotations

import re

from telecode_evals.config import RegexScorer
from telecode_evals.dataset import Item
from telecode_evals.records import Score
from telecode_evals.scorers.base import answer_value, as_text, passed
from telecode_evals.targets.base import Response


class Regex:
    def __init__(self, config: RegexScorer) -> None:
        self.name = config.name or config.type
        self.step = config.step
        flags = 0
        for flag in config.flags:
            flags |= getattr(re, flag)
        self.pattern = re.compile(config.pattern, flags)

    def score(self, item: Item, response: Response) -> Score:
        return passed(bool(self.pattern.search(as_text(answer_value(response, self.step)))))
