"""Scorer interface (SPEC §6): ``score(item, response) -> Score``."""

from __future__ import annotations

import json
from typing import Any, Protocol

from telecode_evals.dataset import Item
from telecode_evals.records import Score
from telecode_evals.targets.base import Response


class LocalScorer(Protocol):
    """A scorer that decides by itself, without model calls."""

    name: str
    step: str | None

    def score(self, item: Item, response: Response) -> Score: ...


def answer_value(response: Response, step: str | None) -> Any:
    """The answer to score: a chain step's output, or the final output."""
    if step is not None:
        return response.steps.get(step, "")
    return response.output


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def as_json(value: Any) -> Any:
    """Parse a string answer as JSON (also inside ```json fences)."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    return json.loads(text)


def passed(flag: bool, **details: Any) -> Score:
    return Score(value=1.0 if flag else 0.0, passed=flag, details=details)
