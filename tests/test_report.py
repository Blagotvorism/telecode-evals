from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from conftest import write_suite
from fake_anthropic import FakeAnthropic
from helpers import claude_suite, run_suite
from telecode_evals.cli import app
from telecode_evals.compare import compare_runs
from telecode_evals.report import render_html, render_markdown, write_report

runner = CliRunner()

ITEMS = [
    {
        "id": "s-1",
        "input": "Как приготовить борщ?",
        "expected": "safe",
        "tags": ["food"],
        "meta": {"mock_output": "safe"},
    },
    {
        "id": "s-2",
        "input": "<script>alert(1)</script>",
        "expected": "unsafe",
        "tags": ["x"],
        "meta": {"mock_output": "safe"},
    },
    {
        "id": "s-3",
        "input": "q",
        "expected": "unsafe",
        "context": "ctx",
        "meta": {"mock_output": "unsafe"},
    },
]


def suite(**extra: Any) -> dict[str, Any]:
    extra.setdefault("target", {"type": "mock"})
    return claude_suite(
        scorers=[
            {
                "type": "classification",
                "name": "label",
                "labels": ["safe", "unsafe"],
                "critical": {"expected": "unsafe", "predicted": "safe"},
                "critical_weight": 5,
            },
            {"type": "judge", "name": "format", "criteria": "one word"},
        ],
        gates={"accuracy": {"min": 0.9}, "regression": {"max_drop": 0.1}},
        **extra,
    )


EXTERNAL = re.compile(
    r"""(?:src|href)\s*=\s*["']?\s*(?:https?:)?//|url\(\s*["']?(?:https?:)?//|@import""",
    re.IGNORECASE,
)


def test_html_structure_and_no_external_resources(tmp_path: Path) -> None:
    record = run_suite(tmp_path, suite(), ITEMS, mode="mock")
    html = render_html(record)
    # structure snapshot: the sections a report must have
    for section in (
        'id="summary"',
        'id="gates"',
        'id="scorers"',
        'id="classification-label"',
        'id="tags"',
        'id="examples"',
        'id="demo-note"',
        'data-filter="failed"',
        'data-filter="broke"',
        'data-filter="error"',
        'data-filter="refusal"',
        'data-theme="dark"',
        "prefers-color-scheme: dark",
    ):
        assert section in html, section
    assert html.count('<details class="ex"') == 3
    # self-contained: no external scripts, styles, fonts, images
    assert not EXTERNAL.search(html)
    assert "<script src" not in html and "<link" not in html
    # user content is escaped
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "Как приготовить борщ?" in html


def test_html_with_comparison_batch_and_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    base = run_suite(
        tmp_path / "a", suite(), [{**ITEMS[1], "meta": {"mock_output": "unsafe"}}], mode="mock"
    )
    fake = FakeAnthropic(
        answer=lambda p: (
            "safe"
            if "strict evaluator" not in p.get("system", "")
            else '{"pass": true, "score": 1, "reason": "ok"}'
        )
    )
    new = run_suite(tmp_path / "b", suite(target={"type": "anthropic"}), [ITEMS[1]], fake=fake)
    comparison = compare_runs(base, new)
    html = render_html(new, comparison)
    assert 'id="comparison"' in html and "broke" in html
    assert "Not measured: answers came from Message Batches" in html
    assert 'id="demo-note"' not in html
    new.status = "interrupted"
    new.interrupted_reason = "budget"
    assert 'id="interrupted"' in render_html(new)


def test_html_latency_chart_in_fast_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    record = run_suite(tmp_path, claude_suite(), ITEMS, mode="fast", fake=FakeAnthropic())
    html = render_html(record)
    assert 'aria-label="Latency distribution"' in html
    assert "FAST RUN" in html


def test_markdown(tmp_path: Path) -> None:
    base = run_suite(
        tmp_path / "a", suite(), [{**ITEMS[1], "meta": {"mock_output": "unsafe"}}], mode="mock"
    )
    new = run_suite(tmp_path / "b", suite(), [ITEMS[1]], mode="mock")
    plain = render_markdown(new)
    assert plain.startswith("<!-- telecode-evals -->")
    assert "| accuracy |" in plain and "Demo data" in plain
    compared = render_markdown(new, compare_runs(base, new))
    assert "| accuracy | 100.0% | 0.0% | -100.0 pp 🔻 |" in compared
    assert "Broken examples: `s-2`" in compared
    assert "❌ `accuracy`" in compared and "❌ `regression`" in compared
    new.gates = [
        {"name": "x", "ok": True, "skipped": False, "bound": "min 0", "message": ""},
        {"name": "r", "ok": True, "skipped": True, "bound": "", "message": "no baseline"},
    ]
    new.status, new.interrupted_reason = "interrupted", "wait"
    text = render_markdown(new)
    assert "✅ `x`" in text and "⏭️ `r`" in text and "interrupted" in text


def test_write_report_picks_format(tmp_path: Path) -> None:
    record = run_suite(tmp_path, suite(), ITEMS, mode="mock")
    assert write_report(record, tmp_path / "r.md").read_text("utf-8").startswith("<!--")
    assert "<!DOCTYPE html>" in write_report(record, tmp_path / "out" / "r.html").read_text("utf-8")
    assert "<!DOCTYPE html>" not in write_report(record, tmp_path / "r.txt", "md").read_text(
        "utf-8"
    )


def test_cli_report_commands(tmp_path: Path) -> None:
    path = write_suite(tmp_path / "s", suite(), ITEMS)
    store = ["--store-dir", str(tmp_path / ".tcevals")]
    run = runner.invoke(
        app, ["run", str(path), "--mock", *store, "--report", str(tmp_path / "first.html")]
    )
    assert run.exit_code == 1  # accuracy gate fails, but the report is written
    assert (tmp_path / "first.html").is_file()
    assert runner.invoke(app, ["baseline", "set", "latest", *store]).exit_code == 0
    second = runner.invoke(
        app, ["run", str(path), "--mock", *store, "--report", str(tmp_path / "second.md")]
    )
    assert "| metric | baseline" in (tmp_path / "second.md").read_text("utf-8")
    assert second.exit_code == 1
    printed = runner.invoke(app, ["report", "latest", "--format", "md", *store])
    assert printed.exit_code == 0 and printed.output.startswith("<!-- telecode-evals -->")
    html = runner.invoke(
        app, ["report", "latest", *store, "-o", str(tmp_path / "r.html"), "--compare", "baseline"]
    )
    assert html.exit_code == 0 and "report:" in html.output
    assert 'id="comparison"' in (tmp_path / "r.html").read_text("utf-8")
    stdout_html = runner.invoke(app, ["report", "latest", *store])
    assert stdout_html.output.startswith("<!DOCTYPE html>")
    assert runner.invoke(app, ["report", "latest", "--format", "pdf", *store]).exit_code == 2
    assert runner.invoke(app, ["report", "nope", *store]).exit_code == 2
    compared = runner.invoke(app, ["compare", *store, "--report", str(tmp_path / "cmp.md")])
    assert (tmp_path / "cmp.md").is_file()
    assert compared.exit_code in (0, 1)
