from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from conftest import basic_suite, write_suite
from fake_anthropic import FakeAnthropic
from telecode_evals.config import load_suite
from telecode_evals.dataset import load_dataset
from telecode_evals.records import RunMode, RunRecord
from telecode_evals.runner import RunOptions, execute


def no_wait(_state: object) -> float:
    return 0.0


def run_suite(
    folder: Path,
    suite: dict[str, Any],
    items: list[dict[str, Any]] | None = None,
    *,
    mode: RunMode = "batch",
    fake: FakeAnthropic | None = None,
    extra_files: dict[str, str] | None = None,
    overrides: list[str] | None = None,
    **options: Any,
) -> RunRecord:
    path = write_suite(folder, suite, items, extra_files)
    loaded = load_suite(path, overrides or [])
    dataset = load_dataset(loaded.resolve(loaded.suite.dataset))
    run_options = RunOptions(
        mode=mode,
        store_dir=folder / ".tcevals",
        http_client_factory=fake.factory if fake else None,
        fast_wait=no_wait,
        **options,
    )
    return asyncio.run(execute(loaded, dataset, run_options))


def claude_suite(**overrides: Any) -> dict[str, Any]:
    suite = basic_suite(
        target={"type": "anthropic", "model": "claude-haiku-5-5", "effort": "low"},
        run={"poll_interval_s": 0.001},
        scorers=[{"type": "exact"}],
    )
    suite.update(overrides)
    return suite
