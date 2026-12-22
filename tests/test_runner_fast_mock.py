from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fake_anthropic import FakeAnthropic, last_user_text
from helpers import claude_suite, run_suite

ITEMS = [
    {"id": "a", "input": "safe", "expected": "safe"},
    {"id": "b", "input": "unsafe", "expected": "unsafe"},
]


@pytest.fixture(autouse=True)
def _key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")


def test_fast_uses_only_regular_calls(tmp_path: Path) -> None:
    fake = FakeAnthropic()
    messages: list[str] = []
    record = run_suite(
        tmp_path, claude_suite(), ITEMS, mode="fast", fake=fake, progress=messages.append
    )
    assert record.mode == "fast"
    assert fake.batches == {}
    assert len(fake.message_calls) == 2
    assert not any("batches" in seen for seen in fake.requests_seen)
    assert record.results[0].response.latency_ms is not None
    usage = record.results[0].response.usage[0]
    assert usage.batch is False
    assert record.results[0].cost_usd == pytest.approx((100 * 0.10 + 5 * 0.50) / 1e6)
    assert any("full price" in m for m in messages)
    assert any("Worst case" in m for m in messages)


def test_fast_and_batch_send_identical_requests(tmp_path: Path) -> None:
    batch_fake, fast_fake = FakeAnthropic(), FakeAnthropic()
    run_suite(tmp_path / "b", claude_suite(), ITEMS, fake=batch_fake)
    run_suite(tmp_path / "f", claude_suite(), ITEMS, mode="fast", fake=fast_fake)
    assert batch_fake.batch_params == fast_fake.message_calls


def test_fast_shares_cache_with_batch(tmp_path: Path) -> None:
    fake = FakeAnthropic()
    run_suite(tmp_path, claude_suite(), ITEMS, mode="fast", fake=fake)
    again = run_suite(tmp_path, claude_suite(), ITEMS, fake=fake)
    assert fake.batches == {}
    assert all(r.response.cached for r in again.results)


def test_fast_retries_429_then_succeeds(tmp_path: Path) -> None:
    fake = FakeAnthropic(direct_failures=[429, 529])
    record = run_suite(tmp_path, claude_suite(), ITEMS[:1], mode="fast", fake=fake)
    assert record.results[0].response.status == "ok"


def test_fast_gives_up_on_400(tmp_path: Path) -> None:
    fake = FakeAnthropic(direct_failures=[400])
    record = run_suite(tmp_path, claude_suite(), ITEMS[:1], mode="fast", fake=fake)
    assert record.results[0].response.status == "error"
    assert "400" in (record.results[0].response.error or "")


def test_fast_budget(tmp_path: Path) -> None:
    fake = FakeAnthropic(output_tokens=1000)
    suite = claude_suite(run={"max_cost_usd": 0.0006, "concurrency": 1})
    record = run_suite(
        tmp_path, suite, ITEMS * 1 + [{"id": "c", "input": "x"}], mode="fast", fake=fake
    )
    # each worst case ~0.00051 at the full price: only the first fits
    assert len(fake.message_calls) == 1
    assert record.status == "interrupted"


def test_fast_retry_wait_honours_retry_after() -> None:
    import anthropic
    import httpx2
    from tenacity import RetryCallState

    from telecode_evals.direct import _retryable, _wait

    response = httpx2.Response(
        429, headers={"retry-after": "7"}, request=httpx2.Request("POST", "https://x")
    )
    error = anthropic.RateLimitError("slow", response=response, body=None)
    state = RetryCallState(None, None, (), {})
    state.attempt_number = 1
    state.set_exception((type(error), error, None))
    assert _wait(state) == 7.0
    assert _retryable(error)
    assert not _retryable(ValueError())
    bad = httpx2.Response(
        429, headers={"retry-after": "soon"}, request=httpx2.Request("POST", "https://x")
    )
    state.set_exception(
        (anthropic.RateLimitError, anthropic.RateLimitError("x", response=bad, body=None), None)
    )
    assert _wait(state) >= 0


def test_mock_mode_sends_nothing(tmp_path: Path) -> None:
    fake = FakeAnthropic()
    items = [
        {"id": "a", "input": "q", "expected": "safe"},
        {"id": "b", "input": "q", "meta": {"mock_output": "unsafe"}},
        {"id": "c", "input": "q"},
    ]
    record = run_suite(tmp_path, claude_suite(), items, mode="mock", fake=fake)
    assert fake.requests_seen == []
    assert [r.response.output for r in record.results] == ["safe", "unsafe", ""]
    assert all(r.cost_usd == 0 for r in record.results)


def test_mock_mode_from_config(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from conftest import write_suite
    from telecode_evals.cli import app

    suite = claude_suite(run={"mode": "mock"})
    path = write_suite(tmp_path / "s", suite, ITEMS)
    result = CliRunner().invoke(app, ["run", str(path), "--store-dir", str(tmp_path / "st")])
    assert result.exit_code == 0, result.output
    assert "mock (no model calls)" in result.output


def _routing_suite() -> dict[str, Any]:
    return claude_suite(
        target={
            "type": "chain",
            "steps": {
                "classify": {
                    "model": "claude-haiku-5-5",
                    "prompt_template": "classify: {{ input }}",
                },
                "answer": {
                    "model": "claude-sonnet-5-5",
                    "prompt_template": "answer ({{ steps.classify.output }}): {{ input }}",
                    "model_by": {
                        "from": "classify",
                        "map": {"simple": "claude-haiku-5-5", "complex": "claude-sonnet-5-5"},
                    },
                },
            },
        },
        scorers=[
            {"type": "classification", "labels": ["simple", "complex"], "step": "classify"},
            {"type": "contains", "values": ["answer"]},
        ],
    )


def _router_answer(params: dict[str, Any]) -> Any:
    text = last_user_text(params)
    if text.startswith("classify:"):
        return "complex" if "hard" in text else "Simple."
    return f"answered by {params['model']}"


ROUTING_ITEMS = [
    {"id": "e", "input": "easy question", "expected": "simple"},
    {"id": "h", "input": "hard question", "expected": "complex"},
]


def test_chain_routes_and_batches_each_step(tmp_path: Path) -> None:
    fake = FakeAnthropic(answer=_router_answer)
    record = run_suite(tmp_path, _routing_suite(), ROUTING_ITEMS, fake=fake)
    assert len(fake.batches) == 2  # one stage of batches per step
    assert fake.message_calls == []
    by_id = {r.item_id: r.response for r in record.results}
    assert by_id["e"].output == "answered by claude-haiku-5-5"
    assert by_id["h"].output == "answered by claude-sonnet-5-5"
    assert by_id["e"].steps["classify"] == "Simple."
    assert [u.model for u in by_id["h"].usage] == ["claude-haiku-5-5", "claude-sonnet-5-5"]
    assert all(u.batch for u in by_id["h"].usage)
    # the answer step saw the classify output in its prompt
    second = list(fake.batches.values())[1]["requests"]
    assert any("(complex)" in r["params"]["messages"][0]["content"] for r in second)


def test_chain_all_sonnet_variant(tmp_path: Path) -> None:
    fake = FakeAnthropic(answer=_router_answer)
    record = run_suite(
        tmp_path,
        _routing_suite(),
        ROUTING_ITEMS,
        fake=fake,
        overrides=[
            "target.steps.classify.enabled=false",
            "target.steps.answer.model_by=null",
            "target.steps.answer.prompt_template=answer: {{ input }}",
        ],
    )
    assert len(fake.batches) == 1
    assert {r.response.output for r in record.results} == {"answered by claude-sonnet-5-5"}


def test_chain_mock_per_step(tmp_path: Path) -> None:
    items = [
        {
            "id": "x",
            "input": "q",
            "expected": "simple",
            "meta": {"mock": {"classify": "simple", "answer": "fine answer"}},
        }
    ]
    record = run_suite(tmp_path, _routing_suite(), items, mode="mock")
    response = record.results[0].response
    assert response.steps == {"classify": "simple", "answer": "fine answer"}
    assert response.output == "fine answer"


def test_chain_stops_on_refusal(tmp_path: Path) -> None:
    def answer(params: dict[str, Any]) -> Any:
        return {"text": "", "stop_reason": "refusal"}

    record = run_suite(
        tmp_path, _routing_suite(), ROUTING_ITEMS[:1], fake=FakeAnthropic(answer=answer)
    )
    response = record.results[0].response
    assert response.status == "refusal"
    assert "classify" not in response.steps or response.steps["classify"] == ""


def test_dialog_input_and_context(tmp_path: Path) -> None:
    fake = FakeAnthropic()
    items = [
        {
            "id": "d",
            "input": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "what is in the doc?"},
            ],
            "context": "The doc says 42.",
        },
        {"id": "s", "input": "q", "context": ["one", "two"]},
    ]
    suite = claude_suite(
        target={
            "type": "anthropic",
            "system": "Answer.",
            "prompt_template": "{{ context }} | {{ input }}",
        }
    )
    run_suite(tmp_path, suite, items, fake=fake)
    dialog, plain = fake.batch_params
    assert len(dialog["messages"]) == 3
    assert dialog["system"] == "Answer.\n\nContext:\nThe doc says 42."
    assert plain["messages"][0]["content"] == "one\n\ntwo | q"


def test_template_error_is_item_error(tmp_path: Path) -> None:
    suite = claude_suite(target={"type": "anthropic", "prompt_template": "{{ nope }}"})
    record = run_suite(tmp_path, suite, ITEMS[:1], fake=FakeAnthropic())
    assert record.results[0].response.status == "error"
    assert "template" in (record.results[0].response.error or "")


def test_limit_and_tags(tmp_path: Path) -> None:
    items = [
        {"id": "a", "input": "1", "tags": ["x"]},
        {"id": "b", "input": "2", "tags": ["y"]},
        {"id": "c", "input": "3", "tags": ["x"]},
    ]
    record = run_suite(tmp_path, claude_suite(), items, mode="mock", tags=["x"], limit=1)
    assert [r.item_id for r in record.results] == ["a"]
