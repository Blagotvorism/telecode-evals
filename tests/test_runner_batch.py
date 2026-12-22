from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fake_anthropic import FakeAnthropic, last_user_text
from helpers import claude_suite, run_suite
from telecode_evals.batch import describe_states, list_states
from telecode_evals.config import ConfigError

ITEMS = [
    {"id": "a", "input": "safe", "expected": "safe"},
    {"id": "b", "input": "unsafe", "expected": "unsafe"},
    {"id": "c", "input": "Как дела?", "expected": "Как дела?"},
]


@pytest.fixture(autouse=True)
def _key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")


def test_batch_mode_uses_only_batches(tmp_path: Path) -> None:
    fake = FakeAnthropic()
    record = run_suite(tmp_path, claude_suite(), ITEMS, fake=fake)
    assert record.mode == "batch"
    assert record.status == "complete"
    assert [r.response.output for r in record.results] == ["safe", "unsafe", "Как дела?"]
    # no regular Messages API call at all — only the Batches API
    assert not any(seen == "POST /v1/messages" for seen in fake.requests_seen)
    assert fake.message_calls == []
    assert len(fake.batches) == 1
    assert record.batch_ids == ["msgbatch_001"]
    usage = record.results[0].response.usage[0]
    assert usage.batch is True
    # haiku 5.5 batch: (100*0.10 + 5*0.50) * 0.5 / 1e6
    assert record.results[0].cost_usd == pytest.approx((100 * 0.10 + 5 * 0.50) * 0.5 / 1e6)
    assert record.spent_usd == pytest.approx(3 * (100 * 0.10 + 5 * 0.50) * 0.5 / 1e6)
    assert record.results[0].response.latency_ms is None  # not measurable in a batch
    # nothing stays pending after collection
    assert list_states(tmp_path / ".tcevals") == []


def test_request_never_has_sampling_or_prefill(tmp_path: Path) -> None:
    fake = FakeAnthropic()
    run_suite(
        tmp_path,
        claude_suite(target={"type": "anthropic", "system": "Be brief.", "effort": "low"}),
        ITEMS,
        fake=fake,
    )
    for params in fake.batch_params:
        assert not {"temperature", "top_p", "top_k"} & set(params)
        assert params["messages"][-1]["role"] == "user"
        assert params["output_config"] == {"effort": "low"}
        assert params["system"] == "Be brief."
        assert params["max_tokens"] == 1024


def test_cache_reuses_answers(tmp_path: Path) -> None:
    fake = FakeAnthropic()
    run_suite(tmp_path, claude_suite(), ITEMS, fake=fake)
    second = run_suite(tmp_path, claude_suite(), ITEMS, fake=fake)
    assert len(fake.batches) == 1
    assert all(r.response.cached for r in second.results)
    assert second.spent_usd == 0
    assert second.cache_hits == 3
    third = run_suite(tmp_path, claude_suite(), ITEMS, fake=fake, no_cache=True)
    assert len(fake.batches) == 2
    assert not any(r.response.cached for r in third.results)


def test_cache_key_follows_system_file_contents(tmp_path: Path) -> None:
    fake = FakeAnthropic()
    suite = claude_suite(target={"type": "anthropic", "system_file": "system.md"})
    run_suite(tmp_path, suite, ITEMS, fake=fake, extra_files={"system.md": "v1"})
    run_suite(tmp_path, suite, ITEMS, fake=fake, extra_files={"system.md": "v2"})
    assert len(fake.batches) == 2  # edited system prompt -> new requests


def test_repeats_are_real_requests(tmp_path: Path) -> None:
    fake = FakeAnthropic()
    suite = claude_suite(run={"poll_interval_s": 0.001, "repeats": 3})
    record = run_suite(tmp_path, suite, ITEMS[:1], fake=fake)
    assert len(record.results) == 3
    assert len(fake.batch_params) == 3
    assert [r.repeat for r in record.results] == [0, 1, 2]


def test_chunks_and_polling(tmp_path: Path) -> None:
    fake = FakeAnthropic(polls_before_end=3)
    messages: list[str] = []
    suite = claude_suite(run={"poll_interval_s": 0.001, "batch_chunk_size": 2})
    record = run_suite(tmp_path, suite, ITEMS, fake=fake, progress=messages.append)
    assert len(fake.batches) == 2
    assert record.status == "complete"
    assert any("waiting" in m for m in messages)
    assert any("requests sent" in m for m in messages)


def test_refusal_and_truncation(tmp_path: Path) -> None:
    def answer(params: dict[str, Any]) -> Any:
        text = last_user_text(params)
        if text == "unsafe":
            return {"text": "", "stop_reason": "refusal", "stop_details": {"category": "cyber"}}
        if text == "safe":
            return {"text": "sa", "stop_reason": "max_tokens"}
        return text

    record = run_suite(tmp_path, claude_suite(), ITEMS, fake=FakeAnthropic(answer=answer))
    by_id = {r.item_id: r.response for r in record.results}
    assert by_id["b"].status == "refusal"
    assert by_id["b"].refusal_category == "cyber"
    assert by_id["a"].status == "error" and "max_tokens" in (by_id["a"].error or "")
    assert by_id["c"].status == "ok"


def test_errored_and_expired_are_retried_once(tmp_path: Path) -> None:
    calls: dict[str, int] = {}

    def answer(params: dict[str, Any]) -> Any:
        text = last_user_text(params)
        calls[text] = calls.get(text, 0) + 1
        if text == "safe" and calls[text] == 1:
            return {"expired": True}
        if text == "unsafe":
            return {"batch_error": "overloaded_error"}
        if text == "Как дела?":
            return {"batch_error": "invalid_request_error"}
        return text

    record = run_suite(tmp_path, claude_suite(), ITEMS, fake=FakeAnthropic(answer=answer))
    by_id = {r.item_id: r.response for r in record.results}
    assert by_id["a"].status == "ok"  # expired, then retried successfully
    assert calls["unsafe"] == 2  # retried exactly once
    assert by_id["b"].status == "error" and "boom" in (by_id["b"].error or "")
    assert calls["Как дела?"] == 1  # invalid requests are not retried
    assert by_id["c"].status == "error"


def test_canceled_and_missing_results(tmp_path: Path) -> None:
    def answer(params: dict[str, Any]) -> Any:
        text = last_user_text(params)
        if text == "safe":
            return {"canceled": True}
        if text == "unsafe":
            return {"missing": True}
        return text

    record = run_suite(tmp_path, claude_suite(), ITEMS, fake=FakeAnthropic(answer=answer))
    by_id = {r.item_id: r.response for r in record.results}
    assert "canceled" in (by_id["a"].error or "")
    assert "no result" in (by_id["b"].error or "")


def test_budget_stops_before_sending(tmp_path: Path) -> None:
    # every answer really costs about as much as its worst case (1000 output tokens)
    fake = FakeAnthropic(output_tokens=1000)
    suite = claude_suite(
        run={"poll_interval_s": 0.001, "batch_chunk_size": 1, "max_cost_usd": 0.0003}
    )
    record = run_suite(tmp_path, suite, ITEMS, fake=fake)
    # worst case of one request (~0.00026 at batch price) fits once; after it is spent,
    # the next one no longer fits
    assert len(fake.batches) == 1
    assert record.status == "interrupted"
    assert "budget" in (record.interrupted_reason or "")
    skipped = [r for r in record.results if r.response.status == "skipped"]
    assert len(skipped) == 2
    assert record.spent_usd <= 0.0003


def test_budget_freed_by_cheap_answers(tmp_path: Path) -> None:
    fake = FakeAnthropic()  # cheap answers: the reservation is mostly returned
    suite = claude_suite(
        run={"poll_interval_s": 0.001, "batch_chunk_size": 1, "max_cost_usd": 0.0003}
    )
    record = run_suite(tmp_path, suite, ITEMS, fake=fake)
    assert len(fake.batches) == 3
    assert record.status == "complete"


def test_budget_too_small_for_anything(tmp_path: Path) -> None:
    fake = FakeAnthropic()
    suite = claude_suite(run={"poll_interval_s": 0.001, "max_cost_usd": 0.00001})
    record = run_suite(tmp_path, suite, ITEMS, fake=fake)
    assert fake.batches == {}
    assert record.status == "interrupted"
    assert all(r.response.status == "skipped" for r in record.results)


def test_budget_with_unknown_price_is_config_error(tmp_path: Path) -> None:
    suite = claude_suite(
        target={"type": "anthropic", "model": "claude-unknown"},
        run={"poll_interval_s": 0.001, "max_cost_usd": 1},
    )
    with pytest.raises(ConfigError, match="price"):
        run_suite(tmp_path, suite, ITEMS, fake=FakeAnthropic())


def test_unknown_price_without_budget_gives_null_cost(tmp_path: Path) -> None:
    suite = claude_suite(target={"type": "anthropic", "model": "claude-unknown"})
    record = run_suite(tmp_path, suite, ITEMS[:1], fake=FakeAnthropic())
    assert record.results[0].cost_usd is None
    assert any("claude-unknown" in w for w in record.warnings)


def test_wait_timeout_keeps_batch_and_resumes(tmp_path: Path) -> None:
    fake = FakeAnthropic(polls_before_end=10**9)
    suite = claude_suite(run={"poll_interval_s": 0.001, "max_wait_h": 0.0000001})
    first = run_suite(tmp_path, suite, ITEMS, fake=fake)
    assert first.status == "interrupted"
    assert "run the same command again" in (first.interrupted_reason or "")
    assert all(r.response.status == "skipped" for r in first.results)
    pending = describe_states(tmp_path / ".tcevals")
    assert len(pending) == 1 and pending[0]["requests"] == 3
    # the batch finishes later; the same run collects it without sending anything new
    fake.polls_before_end = 0
    suite["run"]["max_wait_h"] = 1
    second = run_suite(tmp_path, suite, ITEMS, fake=fake)
    assert second.status == "complete"
    assert len(fake.batches) == 1  # no second payment
    assert [r.response.output for r in second.results] == ["safe", "unsafe", "Как дела?"]
    assert describe_states(tmp_path / ".tcevals") == []


def test_no_credentials_is_config_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path / "none"))
    import telecode_evals.claude_client as cc

    def broken(*_a: object, **_k: object) -> None:
        raise RuntimeError("no credentials")

    monkeypatch.setattr(cc.anthropic, "AsyncAnthropic", broken)
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        run_suite(tmp_path, claude_suite(), ITEMS)
