from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import httpx
import pytest
import respx

from fake_anthropic import FakeAnthropic, last_user_text
from helpers import claude_suite, run_suite

ENTRIES = Path(__file__).parent / "entries"


@pytest.fixture(autouse=True)
def _key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")


def _command_suite(script: str, mode: str = "request", **target: object) -> dict[str, object]:
    return claude_suite(
        target={
            "type": "command",
            "command": [sys.executable, str(ENTRIES / script)],
            "mode": mode,
            **target,
        }
    )


def test_command_request_mode_goes_through_batches(tmp_path: Path) -> None:
    fake = FakeAnthropic(answer=lambda p: f"model says: {last_user_text(p)}")
    items = [{"id": "a", "input": "привет"}]
    record = run_suite(tmp_path, _command_suite("request_entry.py"), items, fake=fake)
    response = record.results[0].response
    assert response.status == "ok", response.error
    assert response.output == "MODEL SAYS: ПРИВЕТ"
    assert fake.message_calls == [] and len(fake.batches) == 1
    params = fake.batch_params[0]
    assert params["system"].startswith("Project prompt")
    assert response.steps == {"draft": "model says: привет"}
    assert response.usage[0].batch is True


def test_command_request_mode_multi_step(tmp_path: Path) -> None:
    fake = FakeAnthropic(answer=lambda p: last_user_text(p) + "!")
    items = [{"id": "a", "input": "x", "meta": {"entry": "two-step"}}]
    record = run_suite(tmp_path, _command_suite("request_entry.py"), items, fake=fake)
    response = record.results[0].response
    assert response.output == "POLISH: X!!"
    assert len(fake.batches) == 2
    assert [u.model for u in response.usage] == ["claude-haiku-5-5", "claude-sonnet-5-5"]


def test_command_request_mode_fast(tmp_path: Path) -> None:
    fake = FakeAnthropic()
    record = run_suite(
        tmp_path,
        _command_suite("request_entry.py"),
        [{"id": "a", "input": "q"}],
        mode="fast",
        fake=fake,
    )
    assert record.results[0].response.output == "Q"
    assert fake.batches == {} and len(fake.message_calls) == 1


def test_command_request_mode_mock(tmp_path: Path) -> None:
    items = [{"id": "a", "input": "q", "meta": {"mock": {"draft": "mocked"}}}]
    record = run_suite(tmp_path, _command_suite("request_entry.py"), items, mode="mock")
    assert record.results[0].response.output == "MOCKED"


@pytest.mark.parametrize(
    ("entry", "message"),
    [("fail", "exit code 3: project crashed"), ("garbage", "temperature")],
)
def test_command_request_errors(tmp_path: Path, entry: str, message: str) -> None:
    items = [{"id": "a", "input": "q", "meta": {"entry": entry}}]
    record = run_suite(tmp_path, _command_suite("request_entry.py"), items, fake=FakeAnthropic())
    assert record.results[0].response.status == "error"
    assert message in (record.results[0].response.error or "")


def test_command_request_done_locally(tmp_path: Path) -> None:
    items = [{"id": "a", "input": "q", "meta": {"entry": "local"}}]
    fake = FakeAnthropic()
    record = run_suite(tmp_path, _command_suite("request_entry.py"), items, fake=fake)
    assert record.results[0].response.output == "answered locally"
    assert fake.requests_seen == []


def test_command_answer_mode(tmp_path: Path) -> None:
    items = [
        {"id": "j", "input": "мир"},
        {"id": "t", "input": "x", "meta": {"entry": "text"}},
        {"id": "e", "input": "x", "meta": {"entry": "error"}},
    ]
    suite = _command_suite("answer_entry.py", mode="answer", env={"GREETING": "привет"})
    record = run_suite(tmp_path, suite, items, fake=FakeAnthropic())
    by_id = {r.item_id: r for r in record.results}
    assert by_id["j"].response.output == "привет, мир"
    assert by_id["j"].response.usage[0].input_tokens == 10
    assert by_id["j"].cost_usd is not None and by_id["j"].response.latency_ms is not None
    assert by_id["t"].response.output == "plain x ✓"
    assert by_id["t"].cost_usd is None  # no tokens reported -> null, not 0
    assert by_id["e"].response.status == "error"


def test_command_answer_mode_gets_repeat_and_mock_flag(tmp_path: Path) -> None:
    """An entry point that calls a model itself must know the repeat number and that the run is
    --mock (otherwise "free" mock would spend real model calls), and the summary must not claim
    Message Batches when no Anthropic request was made."""
    from telecode_evals.summary import mode_text

    items = [{"id": "a", "input": "x", "meta": {"entry": "env"}}]
    suite = _command_suite("answer_entry.py", mode="answer")
    suite["run"] = {"repeats": 2}
    record = run_suite(tmp_path / "batch", suite, items, fake=FakeAnthropic())
    assert sorted(r.response.output for r in record.results) == [
        "repeat=0 mock=0",
        "repeat=1 mock=0",
    ]
    assert record.api_requests == 0
    assert mode_text(record) == "no Anthropic API requests (the target answered itself)"
    record = run_suite(tmp_path / "mock", suite, items, mode="mock")
    assert {r.response.output for r in record.results} == {"repeat=0 mock=1", "repeat=1 mock=1"}
    assert "TCEVALS_MOCK" not in os.environ  # restored after the run


def test_mode_text_keeps_batch_when_requests_were_made(tmp_path: Path) -> None:
    from telecode_evals.summary import mode_text

    items = [{"id": "a", "input": "q"}]
    record = run_suite(tmp_path, _command_suite("request_entry.py"), items, fake=FakeAnthropic())
    assert record.api_requests == 1
    assert mode_text(record).startswith("batch (Message Batches API")


def test_command_timeout_and_missing_program(tmp_path: Path) -> None:
    items = [{"id": "s", "input": "x", "meta": {"entry": "sleep"}}]
    suite = _command_suite("answer_entry.py", mode="answer", timeout_s=0.5)
    record = run_suite(tmp_path / "a", suite, items)
    assert "timed out" in (record.results[0].response.error or "")
    missing = claude_suite(target={"type": "command", "command": ["no-such-program-xyz"]})
    record = run_suite(tmp_path / "b", missing, [{"id": "a", "input": "q"}])
    assert "cannot start" in (record.results[0].response.error or "")


def test_command_resolves_relative_program(tmp_path: Path) -> None:
    from telecode_evals.targets.command import resolve_program

    (tmp_path / "run.sh").write_text("", encoding="utf-8")
    assert resolve_program(["./run.sh", "a"], tmp_path)[0] == str(tmp_path / "./run.sh")
    assert resolve_program(["python3"], tmp_path)[0] == (shutil.which("python3") or "python3")
    assert resolve_program(["sub/none"], tmp_path)[0] == str(Path("sub/none"))


def test_python_target(tmp_path: Path) -> None:
    shutil.copy(ENTRIES / "py_target.py", tmp_path / "py_target.py")
    items = [
        {"id": "p", "input": "q"},
        {"id": "r", "input": "q", "meta": {"kind": "response"}},
        {"id": "d", "input": "q", "meta": {"kind": "dict"}},
        {"id": "x", "input": "q", "meta": {"kind": "raise"}},
        {"id": "c", "input": "ask", "meta": {"kind": "request"}},
        {"id": "b", "input": "q", "meta": {"kind": "bad-request"}},
    ]
    suite = claude_suite(target={"type": "python", "function": "py_target:answer"})
    fake = FakeAnthropic()
    record = run_suite(tmp_path, suite, items, fake=fake)
    by_id = {r.item_id: r.response for r in record.results}
    assert by_id["p"].output == "plain q"
    assert by_id["r"].output == "from response" and by_id["r"].usage
    assert by_id["d"].output == "from dict"
    assert "bad input" in (by_id["x"].error or "")
    assert by_id["c"].output == "ask" and len(fake.batches) == 1
    assert "top_k" in (by_id["b"].error or "")


def test_python_target_two_steps_and_errors(tmp_path: Path) -> None:
    shutil.copy(ENTRIES / "py_target.py", tmp_path / "py_target.py")
    suite = claude_suite(target={"type": "python", "function": "py_target:two_steps"})
    record = run_suite(tmp_path, suite, [{"id": "a", "input": "q"}], fake=FakeAnthropic())
    assert record.results[0].response.output == "q"
    from telecode_evals.targets.base import RequestError
    from telecode_evals.targets.python import load_function

    with pytest.raises(RequestError, match="cannot import"):
        load_function("missing_module_xyz:f", str(tmp_path))
    with pytest.raises(RequestError, match="not a function"):
        load_function("py_target:not_a_function", str(tmp_path))


@respx.mock
def test_http_target(tmp_path: Path) -> None:
    route = respx.post("https://bot.example/api").mock(
        side_effect=[
            httpx.Response(503, text="busy"),
            httpx.Response(200, json={"data": {"answers": [{"text": "ok!"}]}}),
        ]
    )
    suite = claude_suite(
        target={
            "type": "http",
            "url": "https://bot.example/api",
            "body_template": {"q": "{{ input }}", "nested": ["{{ id }}", 1]},
            "response_path": "$.data.answers[0]['text']",
        }
    )
    record = run_suite(tmp_path, suite, [{"id": "a", "input": "hi"}])
    assert record.results[0].response.output == "ok!"
    assert route.call_count == 2  # 503 retried
    sent = route.calls[-1].request
    assert b'"q":"hi"' in sent.content.replace(b" ", b"")
    again = run_suite(tmp_path, suite, [{"id": "a", "input": "hi"}])
    assert again.results[0].response.cached


@respx.mock
def test_http_target_errors(tmp_path: Path) -> None:
    respx.post("https://bot.example/bad").mock(return_value=httpx.Response(400, text="no"))
    respx.post("https://bot.example/path").mock(return_value=httpx.Response(200, json={"a": 1}))
    bad = claude_suite(target={"type": "http", "url": "https://bot.example/bad"})
    assert "HTTP 400" in (
        run_suite(tmp_path / "a", bad, [{"id": "a", "input": "q"}]).results[0].response.error or ""
    )
    path = claude_suite(
        target={"type": "http", "url": "https://bot.example/path", "response_path": "$.b"}
    )
    assert "nothing at" in (
        run_suite(tmp_path / "b", path, [{"id": "a", "input": "q"}]).results[0].response.error or ""
    )
    tmpl = claude_suite(
        target={"type": "http", "url": "https://bot.example/path", "body_template": "{{ missing }}"}
    )
    assert "template" in (
        run_suite(tmp_path / "c", tmpl, [{"id": "a", "input": "q"}]).results[0].response.error or ""
    )


def test_jsonpath() -> None:
    from telecode_evals.targets.http import JsonPathError, extract

    data = {"a": [{"b": "x"}], "c d": 1}
    assert extract(data, "$") == data
    assert extract(data, "$.a[0].b") == "x"
    assert extract(data, "$['c d']") == 1
    with pytest.raises(JsonPathError, match="start"):
        extract(data, "a")
    with pytest.raises(JsonPathError, match="unsupported"):
        extract(data, "$..a")


@respx.mock
def test_openai_compat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    route = respx.post("https://llm.example/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "local-model",
                "choices": [{"message": {"content": "pong"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 1},
            },
        )
    )
    target = {
        "type": "openai_compat",
        "base_url": "https://llm.example/v1",
        "model": "local-model",
        "api_key_env": "LOCAL_KEY",
        "system": "Be short.",
        "temperature": 0,
    }
    suite = claude_suite(target=target, pricing={"local-model": {"input": 1, "output": 1}})
    missing = run_suite(tmp_path / "a", suite, [{"id": "a", "input": "ping"}])
    assert "LOCAL_KEY" in (missing.results[0].response.error or "")
    monkeypatch.setenv("LOCAL_KEY", "secret")
    items = [
        {"id": "a", "input": "ping"},
        {"id": "d", "input": [{"role": "user", "content": "ping"}], "context": "ctx"},
    ]
    record = run_suite(tmp_path / "b", suite, items)
    assert record.results[0].response.output == "pong"
    assert record.results[0].cost_usd == pytest.approx(8 / 1e6)
    body = route.calls[0].request.content.decode()
    assert '"temperature":0' in body.replace(" ", "")
    assert route.calls[0].request.headers["authorization"] == "Bearer secret"
    # the key never reaches the stored run
    assert "secret" not in record.model_dump_json()
    mock = run_suite(
        tmp_path / "c", suite, [{"id": "a", "input": "q", "expected": "m"}], mode="mock"
    )
    assert mock.results[0].response.output == "m"


@respx.mock
def test_openai_compat_bad_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    respx.post("https://llm.example/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": []})
    )
    suite = claude_suite(
        target={
            "type": "openai_compat",
            "base_url": "https://llm.example/v1",
            "model": "m",
            "prompt_template": "{{ nope }}",
        }
    )
    record = run_suite(tmp_path, suite, [{"id": "a", "input": "q"}])
    assert "template" in (record.results[0].response.error or "")
    suite["target"]["prompt_template"] = "{{ input }}"
    record = run_suite(tmp_path / "x", suite, [{"id": "a", "input": "q"}])
    assert "openai_compat" in (record.results[0].response.error or "")


def test_mock_target(tmp_path: Path) -> None:
    suite = claude_suite(target={"type": "mock"})
    record = run_suite(tmp_path, suite, [{"id": "a", "input": "q", "expected": {"x": 1}}])
    assert record.results[0].response.output == {"x": 1}
    assert record.results[0].cost_usd == 0


def test_command_windows_line_endings(tmp_path: Path) -> None:
    """A program on Windows ends lines with CRLF; the answer must not keep the CR."""
    script = tmp_path / "crlf.py"
    script.write_text(
        "import sys\nsys.stdin.read()\nsys.stdout.buffer.write(b'line one\\r\\nline two\\r\\n')\n",
        encoding="utf-8",
    )
    suite = claude_suite(target={"type": "command", "command": [sys.executable, str(script)]})
    record = run_suite(tmp_path / "run", suite, [{"id": "c", "input": "q"}])
    assert record.results[0].response.output == "line one\nline two"
