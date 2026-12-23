"""Records of a run: what is stored in ``.tcevals/runs`` and shown in reports."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from telecode_evals.targets.base import Response

RunMode = Literal["batch", "fast", "mock"]


class Score(BaseModel):
    value: float = 0.0
    passed: bool = False
    details: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class UnitResult(BaseModel):
    """One example × one repeat."""

    item_id: str
    repeat: int = 0
    tags: list[str] = Field(default_factory=list)
    input: Any = None
    expected: Any = None
    context: Any = None
    response: Response
    cost_usd: float | None = None
    scores: dict[str, Score] = Field(default_factory=dict)


class RunRecord(BaseModel):
    id: str
    suite: str
    label: str | None = None
    created_at: str
    mode: RunMode
    status: Literal["complete", "interrupted"] = "complete"
    interrupted_reason: str | None = None
    package_version: str
    git_commit: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    batch_ids: list[str] = Field(default_factory=list)
    # Anthropic requests the run needed (sent or taken from the cache); None in records before 0.1.3
    api_requests: int | None = None
    cache_hits: int = 0
    spent_usd: float = 0.0
    judge_spent_usd: float = 0.0
    batch_wait_s: float | None = None
    warnings: list[str] = Field(default_factory=list)
    results: list[UnitResult] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    gates: list[dict[str, Any]] = Field(default_factory=list)
