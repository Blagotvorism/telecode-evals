from __future__ import annotations

import json
from typing import Any

from telecode_evals.config import RankingScorer
from telecode_evals.dataset import Item
from telecode_evals.records import Score
from telecode_evals.scorers.base import answer_value
from telecode_evals.targets.base import Response


def as_list(value: Any) -> list[str] | None:
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str):
        try:
            data = json.loads(value)
        except ValueError:
            return None
        if isinstance(data, list):
            return [str(v) for v in data]
    return None


class Ranking:
    def __init__(self, config: RankingScorer) -> None:
        self.k = config.k
        self.name = config.name or config.type
        self.step = config.step

    def score(self, item: Item, response: Response) -> Score:
        relevant = as_list(item.expected)
        if not relevant:
            return Score(error="`expected` must be a list of relevant ids")
        ranked = as_list(answer_value(response, self.step))
        if ranked is None:
            return Score(passed=False, details={"reason": "answer is not a list of ids"})
        top = ranked[: self.k]
        wanted = set(relevant)
        hits = [x for x in top if x in wanted]
        hit = 1.0 if hits else 0.0
        rank = next((i for i, x in enumerate(ranked, start=1) if x in wanted), None)
        mrr = 1.0 / rank if rank else 0.0
        details = {"hit_at_k": hit, "precision_at_k": len(hits) / self.k, "mrr": mrr, "k": self.k}
        return Score(value=hit, passed=hit == 1.0, details=details)
