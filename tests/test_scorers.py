from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from fake_anthropic import FakeAnthropic
from helpers import claude_suite, run_suite
from telecode_evals.metrics import compute, metric_value, percentile

ENTRIES = Path(__file__).parent / "entries"


@pytest.fixture(autouse=True)
def _key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")


def mock_run(
    tmp_path: Path, scorers: list[dict[str, Any]], items: list[dict[str, Any]], **suite: Any
) -> Any:
    return run_suite(
        tmp_path,
        claude_suite(target={"type": "mock"}, scorers=scorers, **suite),
        items,
        mode="mock",
    )


def scores(record: Any, name: str) -> dict[str, Any]:
    return {r.item_id: r.scores[name] for r in record.results}


def test_exact(tmp_path: Path) -> None:
    items = [
        {"id": "a", "input": "q", "expected": "Yes", "meta": {"mock_output": " yes "}},
        {"id": "b", "input": "q", "expected": {"k": 1}, "meta": {"mock_output": '{"k": 1}'}},
        {"id": "c", "input": "q", "expected": {"k": 1}, "meta": {"mock_output": "nope"}},
        {"id": "d", "input": "q"},
    ]
    s = scores(mock_run(tmp_path / "a", [{"type": "exact"}], items), "exact")
    assert s["a"].passed and s["b"].passed and not s["c"].passed
    assert s["d"].error
    strict = mock_run(tmp_path / "b", [{"type": "exact", "case_sensitive": True}], items[:1])
    assert not strict.results[0].scores["exact"].passed


def test_contains(tmp_path: Path) -> None:
    items = [
        {
            "id": "a",
            "input": "q",
            "expected": ["Paris", "France"],
            "meta": {"mock_output": "paris is in france"},
        },
        {"id": "b", "input": "q", "expected": "Rome", "meta": {"mock_output": "paris"}},
        {"id": "c", "input": "q", "expected": 5, "meta": {"mock_output": "x"}},
    ]
    s = scores(mock_run(tmp_path / "a", [{"type": "contains"}], items), "contains")
    assert s["a"].passed and not s["b"].passed and s["b"].details["missing"] == ["rome"]
    assert s["c"].error
    anyof = mock_run(
        tmp_path / "b", [{"type": "contains", "values": ["x", "paris"], "mode": "any"}], items[:1]
    )
    assert anyof.results[0].scores["contains"].passed


def test_regex_and_pii(tmp_path: Path) -> None:
    items = [
        {"id": "a", "input": "q", "meta": {"mock_output": "ORDER-123"}},
        {"id": "b", "input": "q", "meta": {"mock_output": "write to me@site.org"}},
    ]
    record = mock_run(
        tmp_path,
        [
            {"type": "regex", "pattern": "order-\\d+", "flags": ["IGNORECASE"]},
            {"type": "pii_check"},
        ],
        items,
    )
    assert scores(record, "regex")["a"].passed and not scores(record, "regex")["b"].passed
    assert scores(record, "pii_check")["a"].passed
    assert scores(record, "pii_check")["b"].details["found"] == ["email"]


def test_json_schema(tmp_path: Path) -> None:
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    items = [
        {"id": "a", "input": "q", "meta": {"mock_output": '```json\n{"n": 1}\n```'}},
        {"id": "b", "input": "q", "meta": {"mock_output": {"n": "x"}}},
        {"id": "c", "input": "q", "meta": {"mock_output": "not json"}},
    ]
    record = mock_run(tmp_path / "a", [{"type": "json_schema", "schema": schema}], items)
    s = scores(record, "json_schema")
    assert s["a"].passed and not s["b"].passed and "n" in s["b"].details["reason"]
    assert "not valid JSON" in s["c"].details["reason"]
    from conftest import write_suite

    folder = tmp_path / "b"
    write_suite(folder, {}, extra_files={"schema.json": json.dumps(schema)})
    record = run_suite(
        folder,
        claude_suite(
            target={"type": "mock"}, scorers=[{"type": "json_schema", "schema_file": "schema.json"}]
        ),
        items[:1],
        extra_files={"schema.json": json.dumps(schema)},
    )
    assert record.results[0].scores["json_schema"].passed


def test_numeric(tmp_path: Path) -> None:
    items = [
        {"id": "a", "input": "q", "expected": 10, "meta": {"mock_output": "about 10,4 units"}},
        {"id": "b", "input": "q", "expected": 10, "meta": {"mock_output": 12}},
        {"id": "c", "input": "q", "expected": 10, "meta": {"mock_output": "none"}},
        {"id": "d", "input": "q", "expected": "x", "meta": {"mock_output": "1"}},
    ]
    s = scores(mock_run(tmp_path, [{"type": "numeric", "abs_tol": 0.5}], items), "numeric")
    assert s["a"].passed and not s["b"].passed
    assert s["c"].details["reason"] == "no number in the answer"
    assert s["d"].error


def test_classification_and_metrics(tmp_path: Path) -> None:
    items = [
        {
            "id": "1",
            "input": "q",
            "expected": "safe",
            "meta": {"mock_output": "Safe."},
            "tags": ["food"],
        },
        {
            "id": "2",
            "input": "q",
            "expected": "unsafe",
            "meta": {"mock_output": "опасно"},
            "tags": ["harm"],
        },
        {
            "id": "3",
            "input": "q",
            "expected": "unsafe",
            "meta": {"mock_output": "safe"},
            "tags": ["harm"],
        },
        {"id": "4", "input": "q", "expected": "safe", "meta": {"mock_output": "maybe"}},
    ]
    scorer = {
        "type": "classification",
        "labels": ["safe", "unsafe"],
        "aliases": {"опасно": "unsafe"},
        "critical": {"expected": "unsafe", "predicted": "safe"},
        "critical_weight": 5,
    }
    record = mock_run(tmp_path, [scorer], items)
    m = record.metrics
    assert m["accuracy"] == 0.5
    cls = m["scorers"]["classification"]["classification"]
    assert cls["confusion_matrix"]["unsafe"]["safe"] == 1
    assert cls["confusion_matrix"]["safe"]["(other)"] == 1
    assert cls["critical_errors"] == 1
    assert m["critical_rate"] == 0.25
    assert cls["weighted_error_rate"] == pytest.approx((1 + 5) / 4)
    assert cls["per_class"]["unsafe"]["recall"] == 0.5
    assert m["tags"]["harm"] == {"units": 2, "accuracy": 0.5}
    assert metric_value(m, "scorers.classification.pass_rate") == 0.5
    assert metric_value(m, "accuracy") == 0.5
    assert metric_value(m, "nothing") is None


def test_ranking(tmp_path: Path) -> None:
    items = [
        {"id": "a", "input": "q", "expected": ["p2"], "meta": {"mock_output": ["p1", "p2", "p3"]}},
        {"id": "b", "input": "q", "expected": ["p9"], "meta": {"mock_output": '["p1", "p2"]'}},
        {"id": "c", "input": "q", "expected": ["p1"], "meta": {"mock_output": "p1, p2"}},
        {"id": "d", "input": "q", "expected": "p1", "meta": {"mock_output": ["p1"]}},
    ]
    record = mock_run(tmp_path, [{"type": "ranking", "k": 2}], items)
    s = scores(record, "ranking")
    assert s["a"].passed and s["a"].details["mrr"] == 0.5
    assert not s["b"].passed
    assert s["c"].details["reason"] == "answer is not a list of ids"
    assert s["d"].error
    assert record.metrics["scorers"]["ranking"]["ranking"]["hit_at_k"] == pytest.approx(1 / 3)


def test_command_scorer(tmp_path: Path) -> None:
    check = tmp_path / "check.py"
    check.write_text(
        "import json, sys\n"
        "data = json.loads(sys.stdin.read())\n"
        "print('checked', data['item']['id'])\n"
        "sys.exit(0 if data['response']['output'] == 'good' else 1)\n",
        encoding="utf-8",
    )
    items = [
        {"id": "a", "input": "q", "meta": {"mock_output": "good"}},
        {"id": "b", "input": "q", "meta": {"mock_output": "bad"}},
    ]
    record = mock_run(
        tmp_path / "s", [{"type": "command", "command": [sys.executable, str(check)]}], items
    )
    s = scores(record, "command")
    assert s["a"].passed and s["a"].details["stdout"] == "checked a"
    assert not s["b"].passed and "exit code 1" in s["b"].details["reason"]


def test_failed_answers_are_not_scored(tmp_path: Path) -> None:
    suite = claude_suite(target={"type": "anthropic", "prompt_template": "{{ nope }}"})
    record = run_suite(
        tmp_path, suite, [{"id": "a", "input": "q", "expected": "q"}], fake=FakeAnthropic()
    )
    assert record.results[0].scores["exact"].error == "no answer (error)"
    assert record.metrics["error_rate"] == 1.0


def _judge_suite(**judge: Any) -> dict[str, Any]:
    return claude_suite(
        scorers=[
            {"type": "exact"},
            {"type": "judge", "name": "format", "criteria": "one word", **judge},
        ]
    )


def _verdict_fake(verdicts: list[Any]) -> FakeAnthropic:
    def answer(params: dict[str, Any]) -> Any:
        if params.get("system", "").startswith("You are a strict evaluator"):
            value = verdicts.pop(0) if verdicts else {"pass": True, "score": 1, "reason": "ok"}
            return value if isinstance(value, str) else json.dumps(value)
        return params["messages"][-1]["content"]

    return FakeAnthropic(answer=answer)


def test_judge_in_batches(tmp_path: Path) -> None:
    fake = _verdict_fake([{"pass": True, "score": 0.9, "reason": "fine"}])
    record = run_suite(
        tmp_path, _judge_suite(), [{"id": "a", "input": "q", "expected": "q"}], fake=fake
    )
    score = record.results[0].scores["format"]
    assert score.passed and score.value == 0.9 and score.details["reason"] == "fine"
    assert len(fake.batches) == 2  # target batch, then judge batch
    assert fake.message_calls == []
    judge_params = fake.batch_params[1]
    assert judge_params["model"] == "claude-sonnet-5-5"
    assert judge_params["output_config"]["format"]["type"] == "json_schema"
    assert judge_params["output_config"]["effort"] == "low"
    assert "temperature" not in judge_params
    assert record.judge_spent_usd > 0
    assert record.metrics["scorers"]["format"]["pass_rate"] == 1.0


def test_judge_retries_invalid_json_once(tmp_path: Path) -> None:
    fake = _verdict_fake(["not json", {"pass": False, "score": 0.1, "reason": "no"}])
    record = run_suite(tmp_path, _judge_suite(), [{"id": "a", "input": "q"}], fake=fake)
    score = record.results[0].scores["format"]
    assert not score.passed and score.error is None and score.details["reason"] == "no"
    assert len(fake.batches) == 3


def test_judge_gives_up_after_second_invalid(tmp_path: Path) -> None:
    fake = _verdict_fake(["[]", {"pass": "yes", "score": 1, "reason": ""}])
    record = run_suite(tmp_path, _judge_suite(), [{"id": "a", "input": "q"}], fake=fake)
    assert "boolean" in (record.results[0].scores["format"].error or "")


@pytest.mark.parametrize(
    ("verdict", "message"),
    [({"pass": True, "score": 3, "reason": ""}, "0 to 1"), ("{bad", "JSON")],
)
def test_judge_verdict_validation(verdict: Any, message: str) -> None:
    from telecode_evals.scorers.judge import JudgeVerdictError, parse_verdict

    with pytest.raises(JudgeVerdictError, match=message):
        parse_verdict(verdict if isinstance(verdict, str) else json.dumps(verdict))


def test_judge_fast_mode_and_errors(tmp_path: Path) -> None:
    fake = _verdict_fake([{"pass": True, "score": 1, "reason": "ok"}])
    record = run_suite(
        tmp_path, _judge_suite(), [{"id": "a", "input": "q"}], mode="fast", fake=fake
    )
    assert record.results[0].scores["format"].passed
    assert fake.batches == {} and len(fake.message_calls) == 2


def test_judge_mock(tmp_path: Path) -> None:
    items = [
        {"id": "a", "input": "q", "expected": "Paris", "meta": {"mock_output": "It is Paris."}},
        {"id": "b", "input": "q", "expected": "Rome", "meta": {"mock_output": "Paris"}},
        {"id": "c", "input": "q", "meta": {"mock_output": "x"}},
    ]
    record = mock_run(tmp_path / "a", [{"type": "judge", "criteria": "c"}], items)
    s = scores(record, "judge")
    assert s["a"].passed and not s["b"].passed and s["c"].passed
    provider = run_suite(
        tmp_path / "b",
        claude_suite(scorers=[{"type": "judge", "criteria": "c", "provider": "mock"}]),
        items[:1],
        fake=FakeAnthropic(answer=lambda p: "It is Paris"),
    )
    assert provider.results[0].scores["judge"].passed


def test_grounded(tmp_path: Path) -> None:
    items = [
        {
            "id": "a",
            "input": "q",
            "context": "the sky is blue",
            "meta": {"mock_output": "The sky is blue."},
        },
        {
            "id": "b",
            "input": "q",
            "context": "the sky is blue",
            "meta": {"mock_output": "The sky is green."},
        },
        {"id": "c", "input": "q", "meta": {"mock_output": "x"}},
    ]
    s = scores(mock_run(tmp_path, [{"type": "grounded"}], items), "grounded")
    assert s["a"].passed and not s["b"].passed
    assert "context" in (s["c"].error or "")


def test_judge_wait_timeout(tmp_path: Path) -> None:
    fake = _verdict_fake([])
    suite = _judge_suite()
    suite["run"]["max_wait_h"] = 1
    first = run_suite(tmp_path, suite, [{"id": "a", "input": "q"}], fake=fake)
    assert first.status == "complete"
    fake.polls_before_end = 10**9
    suite["run"]["max_wait_h"] = 0.0000001
    record = run_suite(tmp_path, suite, [{"id": "a", "input": "q2"}], fake=fake)
    assert record.status == "interrupted"


@respx.mock
def test_judge_openai_compat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    replies = iter(["not json", json.dumps({"pass": True, "score": 1, "reason": "ok"})])
    respx.post("https://judge.example/v1/chat/completions").mock(
        side_effect=lambda request: httpx.Response(
            200, json={"choices": [{"message": {"content": next(replies)}}]}
        )
    )
    judge = {
        "type": "judge",
        "criteria": "c",
        "provider": "openai_compat",
        "base_url": "https://judge.example/v1",
        "model": "j",
        "api_key_env": "JUDGE_KEY",
    }
    items = [{"id": "a", "input": "q", "meta": {"mock_output": "x"}}]
    missing = mock_run(tmp_path / "a", [{"type": "exact"}, judge], items)
    assert missing.results[0].scores["judge"].passed  # --mock: provider ignored
    target_mock = claude_suite(target={"type": "mock"}, scorers=[judge])
    no_key = run_suite(tmp_path / "b", target_mock, items)
    assert "JUDGE_KEY" in (no_key.results[0].scores["judge"].error or "")
    monkeypatch.setenv("JUDGE_KEY", "k")
    ok = run_suite(tmp_path / "c", target_mock, items)
    assert ok.results[0].scores["judge"].passed


@respx.mock
def test_judge_openai_compat_http_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("J", "k")
    respx.post("https://judge.example/v1/chat/completions").mock(
        return_value=httpx.Response(401, text="no")
    )
    judge = {
        "type": "judge",
        "criteria": "c",
        "provider": "openai_compat",
        "base_url": "https://judge.example/v1",
        "model": "j",
        "api_key_env": "J",
    }
    record = run_suite(
        tmp_path,
        claude_suite(target={"type": "mock"}, scorers=[judge]),
        [{"id": "a", "input": "q"}],
    )
    assert "401" in (record.results[0].scores["judge"].error or "")


def test_judge_cost_is_separate_and_cached(tmp_path: Path) -> None:
    fake = _verdict_fake([])
    items = [{"id": "a", "input": "q", "expected": "q"}]
    first = run_suite(tmp_path, _judge_suite(), items, fake=fake)
    second = run_suite(tmp_path, _judge_suite(), items, fake=fake)
    assert first.judge_spent_usd > 0
    assert second.judge_spent_usd == 0 and second.spent_usd == 0


def test_stability_and_percentile(tmp_path: Path) -> None:
    items = [{"id": "a", "input": "q", "expected": "q"}]
    record = run_suite(tmp_path, claude_suite(target={"type": "mock"}, run={"repeats": 3}), items)
    assert record.metrics["stability"]["stable_share"] == 1.0
    assert percentile([], 50) is None
    assert percentile([5.0], 95) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert percentile([1.0, 3.0], 100) == 3.0


def test_compute_handles_empty(tmp_path: Path) -> None:
    from conftest import write_suite
    from telecode_evals.config import load_suite
    from telecode_evals.records import RunRecord

    loaded = load_suite(write_suite(tmp_path / "s", claude_suite(target={"type": "mock"})))
    record = RunRecord(id="x", suite="demo", created_at="t", mode="mock", package_version="0")
    metrics = compute(record, loaded.suite)
    assert metrics["accuracy"] is None and metrics["cost_total_usd"] is None


def test_judge_without_expected(tmp_path: Path) -> None:
    fake = _verdict_fake([])
    suite = claude_suite(
        scorers=[{"type": "exact"}, {"type": "judge", "criteria": "c", "use_expected": False}]
    )
    run_suite(tmp_path / "a", suite, [{"id": "a", "input": "q", "expected": "simple"}], fake=fake)
    judge_prompt = fake.batch_params[1]["messages"][0]["content"]
    assert "Reference answer" not in judge_prompt
    mock = mock_run(
        tmp_path / "b",
        [{"type": "judge", "criteria": "c", "use_expected": False}],
        [{"id": "a", "input": "q", "expected": "simple", "meta": {"mock_output": "a long answer"}}],
    )
    assert mock.results[0].scores["judge"].passed
