from __future__ import annotations

import pytest

from telecode_evals.budget import Budget, BudgetUnknownPrice
from telecode_evals.config import ModelPrice
from telecode_evals.pricing import PriceTable
from telecode_evals.targets.base import (
    ClaudeRequest,
    RequestError,
    Response,
    Usage,
    validate_request_params,
)
from telecode_evals.targets.usage import parse_usage


def test_table_and_batch_discount() -> None:
    table = PriceTable.load()
    assert table.batch_discount == 0.5
    regular = table.cost(Usage(model="claude-sonnet-5-5", input_tokens=1_000_000))
    batch = table.cost(Usage(model="claude-sonnet-5-5", input_tokens=1_000_000, batch=True))
    assert regular == pytest.approx(2.0)
    assert batch == pytest.approx(1.0)


def test_tiers_and_cache_read() -> None:
    table = PriceTable.load()
    long_prompt = Usage(model="claude-haiku-5-5", input_tokens=200_000, output_tokens=1000)
    assert table.cost(long_prompt) == pytest.approx((200_000 * 0.5 + 1000 * 2.5) / 1e6)
    cached = Usage(model="claude-sonnet-5-5", input_tokens=10, cache_read_tokens=1000)
    assert table.cost(cached) == pytest.approx((10 * 2 + 1000 * 0.1) / 1e6)
    unknown_cache = Usage(model="claude-haiku-5-5", input_tokens=10, cache_read_tokens=5)
    assert table.cost(unknown_cache) is None
    assert any("cache-read" in w for w in table.warnings)


def test_overrides_and_unknown() -> None:
    table = PriceTable.load({"mine": ModelPrice(input=1, output=2), "half": ModelPrice()})
    assert table.cost(Usage(model="mine", input_tokens=1_000_000)) == pytest.approx(1.0)
    assert table.cost(Usage(model="half")) is None
    assert table.cost(Usage(model="nobody")) is None
    assert table.total([]) is None
    assert table.total([Usage(model="mine"), Usage(model="nobody")]) is None
    assert len(table.warnings) == 2


def test_estimate_is_worst_case() -> None:
    table = PriceTable.load()
    request = ClaudeRequest(
        params={
            "model": "claude-haiku-5-5",
            "max_tokens": 1000,
            "messages": [{"role": "user", "content": "x" * 2000}],
        }
    )
    estimate = table.estimate(request, batch=True)
    assert estimate is not None and estimate > 1000 * 0.5 * 0.5 / 1e6


def test_budget() -> None:
    budget = Budget(limit=1.0)
    assert budget.try_reserve(0.6, "m")
    assert not budget.try_reserve(0.6, "m")
    budget.settle(0.6, 0.1)
    assert budget.try_reserve(0.6, "m")
    with pytest.raises(BudgetUnknownPrice):
        budget.try_reserve(None, "m")
    assert Budget(limit=None).try_reserve(None, "m")


def test_validate_request_params() -> None:
    ok = {"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": "q"}]}
    assert validate_request_params(ok, "x") == ok
    for bad, message in [
        ([], "JSON object"),
        ({**ok, "top_p": 1}, "top_p"),
        ({"model": "m", "messages": []}, "max_tokens"),
        ({**ok, "stream": True}, "stream"),
        ({**ok, "messages": []}, "non-empty"),
        ({**ok, "messages": [{"role": "assistant", "content": "a"}]}, "prefill"),
    ]:
        with pytest.raises(RequestError, match=message):
            validate_request_params(bad, "x")


def test_response_helpers_and_usage_parsing() -> None:
    assert Response(output=None).output_text() == ""
    assert Response(output={"a": "я"}).output_text() == '{"a": "я"}'
    assert Response(status="error").failed
    assert parse_usage({"usage": [{"model": "m", "input_tokens": 2}, {"no": "model"}]}) == [
        Usage(model="m", input_tokens=2)
    ]
    assert parse_usage({"input_tokens": 3}, default_model="d") == [Usage(model="d", input_tokens=3)]
    assert parse_usage({"output": "x"}) == []
