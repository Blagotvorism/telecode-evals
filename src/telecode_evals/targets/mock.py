"""``mock`` target and the shared mock answers of ``--mock`` mode (SPEC §5)."""

from __future__ import annotations

from typing import Any

from telecode_evals.dataset import Item
from telecode_evals.targets.base import Response


def mock_answer(item: Item, step: str | None = None) -> Any:
    """``meta.mock.<step>`` for chain steps, else ``meta.mock_output``, else ``expected``."""
    if step:
        per_step = item.meta.get("mock")
        if isinstance(per_step, dict) and step in per_step:
            return per_step[step]
    if "mock_output" in item.meta:
        return item.meta["mock_output"]
    if item.expected is not None:
        return item.expected
    return ""


def mock_text(item: Item, step: str | None = None) -> str:
    value = mock_answer(item, step)
    if isinstance(value, str):
        return value
    import json

    return json.dumps(value, ensure_ascii=False)


class MockTargetImpl:
    def cache_material(self, item: Item, repeat: int) -> str | None:
        return None  # nothing to save: answers are free and instant

    async def invoke(self, item: Item, repeat: int) -> Response:
        return Response(output=mock_answer(item), cost_usd=0.0)  # no latency: nothing ran
