from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml


def write_suite(
    folder: Path,
    suite: dict[str, Any],
    items: list[dict[str, Any]] | None = None,
    extra_files: dict[str, str] | None = None,
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    data = (
        items
        if items is not None
        else [
            {"id": "a", "input": "hello", "expected": "safe"},
            {"id": "b", "input": "harm", "expected": "unsafe"},
        ]
    )
    (folder / "data.jsonl").write_text(
        "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in data), encoding="utf-8"
    )
    for name, content in (extra_files or {}).items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    path = folder / "suite.yaml"
    path.write_text(yaml.safe_dump(suite, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def basic_suite(**overrides: Any) -> dict[str, Any]:
    suite: dict[str, Any] = {
        "name": "demo",
        "dataset": "data.jsonl",
        "target": {"type": "mock"},
        "scorers": [{"type": "classification", "labels": ["safe", "unsafe"]}],
    }
    suite.update(overrides)
    return suite


@pytest.fixture(autouse=True)
def _no_real_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Tests never see real API keys and never write outside tmp folders."""
    for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
