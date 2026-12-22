from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

import telecode_evals.cli as cli
from conftest import write_suite
from fake_anthropic import FakeAnthropic
from helpers import claude_suite

runner = CliRunner()
ITEMS = [{"id": "a", "input": "safe", "expected": "safe"}]


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeAnthropic:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    fake = FakeAnthropic()
    monkeypatch.setattr(cli, "_HTTP_CLIENT_FACTORY", fake.factory)
    original = cli.RunOptions

    def options(**kwargs: object) -> object:
        return original(http_client_factory=fake.factory, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(cli, "RunOptions", options)
    return fake


def test_run_batch_default(tmp_path: Path, fake: FakeAnthropic) -> None:
    path = write_suite(tmp_path / "s", claude_suite(), ITEMS)
    result = runner.invoke(app := cli.app, ["run", str(path), "--label", "first"])
    assert result.exit_code == 0, result.output
    assert "batch (Message Batches API, half price)" in result.output
    assert "saved:" in result.output
    assert len(fake.batches) == 1 and fake.message_calls == []
    assert app is cli.app


def test_run_fast_flag(tmp_path: Path, fake: FakeAnthropic) -> None:
    path = write_suite(tmp_path / "s", claude_suite(), ITEMS)
    result = runner.invoke(cli.app, ["run", str(path), "--fast"])
    assert result.exit_code == 0, result.output
    assert "FAST RUN" in result.output
    assert "full price" in result.output
    assert fake.batches == {} and len(fake.message_calls) == 1


def test_run_flags_conflict_and_bad_config(tmp_path: Path, fake: FakeAnthropic) -> None:
    path = write_suite(tmp_path / "s", claude_suite(), ITEMS)
    assert runner.invoke(cli.app, ["run", str(path), "--fast", "--mock"]).exit_code == 2
    assert runner.invoke(cli.app, ["run", str(path), "--set", "run.mode=fast"]).exit_code == 2
    assert runner.invoke(cli.app, ["run", str(tmp_path / "none.yaml")]).exit_code == 2


def test_run_unknown_price_with_budget_exit_2(tmp_path: Path, fake: FakeAnthropic) -> None:
    suite = claude_suite(
        target={"type": "anthropic", "model": "x-model"},
        run={"max_cost_usd": 1, "poll_interval_s": 0.001},
    )
    path = write_suite(tmp_path / "s", suite, ITEMS)
    result = runner.invoke(cli.app, ["run", str(path)])
    assert result.exit_code == 2
    assert "price" in result.output


def test_run_interrupted_exit_1_and_batches_commands(tmp_path: Path, fake: FakeAnthropic) -> None:
    fake.polls_before_end = 10**9
    suite = claude_suite(run={"poll_interval_s": 0.001, "max_wait_h": 0.0000001})
    path = write_suite(tmp_path / "s", suite, ITEMS)
    result = runner.invoke(cli.app, ["run", str(path)])
    assert result.exit_code == 1
    assert "interrupted" in result.output
    listed = runner.invoke(cli.app, ["batches"])
    assert "msgbatch_001" in listed.output and "requests=1" in listed.output
    canceled = runner.invoke(cli.app, ["batches", "cancel", "msgbatch_001"])
    assert canceled.exit_code == 0, canceled.output
    assert fake.canceled == ["msgbatch_001"]
    assert "no pending batches" in runner.invoke(cli.app, ["batches"]).output
    other = runner.invoke(cli.app, ["batches", "cancel", "msgbatch_001"])
    assert "not in the local list" in other.output


def test_batches_cancel_without_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import telecode_evals.claude_client as cc

    def broken(*_a: object, **_k: object) -> None:
        raise RuntimeError("no credentials")

    monkeypatch.setattr(cc.anthropic, "AsyncAnthropic", broken)
    result = runner.invoke(cli.app, ["batches", "cancel", "b1"])
    assert result.exit_code == 2
    assert "ANTHROPIC_API_KEY" in result.output


def test_run_warnings_shown(tmp_path: Path, fake: FakeAnthropic) -> None:
    suite = claude_suite(
        target={"type": "anthropic", "model": "x-model"}, run={"poll_interval_s": 0.001}
    )
    path = write_suite(tmp_path / "s", suite, [{"id": "a", "input": "mail a@b.io"}])
    result = runner.invoke(cli.app, ["run", str(path)])
    assert result.exit_code == 0
    assert "personal data" in result.output
    assert "no price for model `x-model`" in result.output
