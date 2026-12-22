from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from conftest import write_suite
from helpers import claude_suite, run_suite
from telecode_evals.cli import app
from telecode_evals.compare import check_gates, compare_runs, item_outcomes, suite_of
from telecode_evals.config import Gate
from telecode_evals.records import RunRecord
from telecode_evals.store import FileRunStore, RunNotFound

runner = CliRunner()


def items(outputs: dict[str, str]) -> list[dict[str, Any]]:
    return [
        {
            "id": k,
            "input": "q",
            "expected": "safe" if k != "x" else "unsafe",
            "meta": {"mock_output": v},
        }
        for k, v in outputs.items()
    ]


def suite(**gates: Any) -> dict[str, Any]:
    return claude_suite(
        target={"type": "mock"},
        scorers=[
            {
                "type": "classification",
                "labels": ["safe", "unsafe"],
                "critical": {"expected": "unsafe", "predicted": "safe"},
            }
        ],
        gates=gates,
    )


def test_store_lookup(tmp_path: Path) -> None:
    store = FileRunStore(tmp_path / ".tcevals")
    with pytest.raises(RunNotFound, match="no runs yet"):
        store.load("latest")
    first = run_suite(tmp_path, suite(), items({"a": "safe"}))
    second = run_suite(tmp_path, suite(), items({"a": "unsafe"}))
    second.id = first.id[:-3] + "zzz"
    path = store.save(first)
    store.save(second)
    assert store.load("latest").id in {first.id, second.id}
    assert store.load(first.id).id == first.id
    assert store.load(path).id == first.id
    with pytest.raises(RunNotFound, match="several runs"):
        store.load(first.id[:8])
    with pytest.raises(RunNotFound, match="not found"):
        store.load("nope")
    with pytest.raises(RunNotFound, match="no baseline"):
        store.load("baseline", "demo")
    store.set_baseline(first)
    assert store.load("baseline").id == first.id
    assert store.baseline("demo") is not None
    assert store.baseline("other") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(RunNotFound, match="cannot read"):
        store.load(str(bad))


def test_compare_runs(tmp_path: Path) -> None:
    a = run_suite(
        tmp_path / "a", suite(), items({"a": "safe", "b": "safe", "c": "unsafe", "d": "safe"})
    )
    b = run_suite(
        tmp_path / "b", suite(), items({"a": "safe", "b": "unsafe", "c": "safe", "e": "safe"})
    )
    comparison = compare_runs(a, b, {})
    assert comparison.broke == ["b"]
    assert comparison.fixed == ["c"]
    assert comparison.only_in_a == ["d"] and comparison.only_in_b == ["e"]
    acc = next(d for d in comparison.deltas if d.metric == "accuracy")
    assert acc.a == 0.75 and acc.b == 0.75 and acc.better is None
    assert any(d.metric == "scorers.classification.pass_rate" for d in comparison.deltas)
    a.mode = "fast"
    assert any("not comparable" in w for w in compare_runs(a, b, {}).warnings)
    b.suite = "other"
    assert any("different suites" in w for w in compare_runs(a, b, {}).warnings)


def test_still_failing_and_repeats(tmp_path: Path) -> None:
    a = run_suite(tmp_path / "a", suite(), items({"a": "unsafe"}))
    b = run_suite(tmp_path / "b", suite(), items({"a": "unsafe"}))
    assert compare_runs(a, b, {}).still_failing == ["a"]
    assert item_outcomes(a) == {"a": False}


def test_gates() -> None:
    metrics = {
        "accuracy": 0.8,
        "critical_rate": 0.05,
        "cost_per_item_usd": None,
        "scorers": {"f": {"pass_rate": 1.0}},
    }
    gates = {
        "accuracy": Gate(min=0.9),
        "critical_rate": Gate(max=0.02),
        "scorers.f.pass_rate": Gate(min=0.5, max=1.0),
        "cost_per_item_usd": Gate(max=1),
        "regression": Gate(max_drop=0.05),
    }
    results = {g.name: g for g in check_gates(gates, metrics, None)}
    assert not results["accuracy"].ok and "below 0.9" in results["accuracy"].message
    assert not results["critical_rate"].ok and "above" in results["critical_rate"].message
    assert results["scorers.f.pass_rate"].ok
    assert not results["cost_per_item_usd"].ok and "unknown" in results["cost_per_item_usd"].message
    assert results["regression"].skipped
    base = {"accuracy": 0.9, "error_rate": 0.0}
    reg = check_gates({"regression": Gate(max_drop=0.05)}, metrics, base)[0]
    assert not reg.ok and "dropped by 0.1" in reg.message
    lower = check_gates(
        {"regression": Gate(max_drop=0.05, metric="error_rate")}, {"error_rate": 0.02}, base
    )[0]
    assert lower.ok
    unknown = check_gates(
        {"regression": Gate(max_drop=0.05, metric="latency_p50_ms")}, metrics, base
    )[0]
    assert not unknown.ok


def test_suite_of_bad_config() -> None:
    record = RunRecord(
        id="x", suite="s", created_at="t", mode="mock", package_version="0", config={"nope": 1}
    )
    assert suite_of(record) is None
    assert compare_runs(record, record).gates == []


def test_cli_baseline_compare_and_gates(tmp_path: Path) -> None:
    gates = {"accuracy": {"min": 0.6}, "regression": {"max_drop": 0.1}}
    good = write_suite(tmp_path / "good", suite(**gates), items({"a": "safe", "b": "safe"}))
    bad = write_suite(tmp_path / "bad", suite(**gates), items({"a": "safe", "b": "unsafe"}))
    store = ["--store-dir", str(tmp_path / ".tcevals")]

    assert runner.invoke(app, ["compare", *store]).exit_code == 2  # no runs yet
    first = runner.invoke(app, ["run", str(good), *store, "--label", "v1"])
    assert first.exit_code == 0, first.output
    assert "skip  regression" in first.output
    assert runner.invoke(app, ["compare", *store]).exit_code == 2  # no baseline yet
    assert runner.invoke(app, ["baseline", "set", "nope", *store]).exit_code == 2
    pinned = runner.invoke(app, ["baseline", "set", "latest", *store])
    assert "baseline of `demo`" in pinned.output

    second = runner.invoke(app, ["run", str(bad), *store, "--label", "v2"])
    assert second.exit_code == 1  # regression: 1.0 -> 0.5
    assert "FAIL  regression" in second.output

    result = runner.invoke(app, ["compare", *store])
    assert result.exit_code == 1
    assert "broke (passed → failed): 1 — b" in result.output
    assert "v1" in result.output and "v2" in result.output
    one_arg = runner.invoke(app, ["compare", "latest", *store])
    assert one_arg.exit_code == 1
    runs = FileRunStore(tmp_path / ".tcevals").list_runs("demo")
    same = runner.invoke(app, ["compare", runs[0].id, runs[0].id, *store])
    assert same.exit_code == 0


def test_cli_gate_min_fails_run(tmp_path: Path) -> None:
    path = write_suite(tmp_path / "s", suite(accuracy={"min": 0.99}), items({"a": "unsafe"}))
    result = runner.invoke(app, ["run", str(path), "--store-dir", str(tmp_path / "st")])
    assert result.exit_code == 1
    assert "FAIL  accuracy" in result.output


def test_run_ids_are_unique_within_a_second(tmp_path: Path) -> None:
    ids = {run_suite(tmp_path, suite(), items({"a": "safe"})).id for _ in range(3)}
    assert len(ids) == 3


def test_latest_is_the_newest_even_within_a_second(tmp_path: Path) -> None:
    store = FileRunStore(tmp_path / ".tcevals")
    for output in ("safe", "unsafe", "safe", "unsafe"):
        store.save(run_suite(tmp_path, suite(), items({"a": output})))
        assert store.load("latest").results[0].response.output == output
