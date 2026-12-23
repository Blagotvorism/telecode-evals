"""SPEC §14: every CLI command works on the three demo suites without an API key."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

import telecode_evals.cli as cli
from fake_anthropic import FakeAnthropic

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
runner = CliRunner()


def node_ok() -> bool:
    node = shutil.which("node")
    if not node:
        return False
    out = subprocess.run([node, "--version"], capture_output=True, text=True, check=False)
    major, minor = (int(x) for x in out.stdout.strip().lstrip("v").split(".")[:2])
    return (major, minor) >= (23, 6)


needs_node = pytest.mark.skipif(not node_ok(), reason="Node.js 23.6+ is not available")


def store(tmp_path: Path) -> list[str]:
    return ["--store-dir", str(tmp_path / ".tcevals")]


@pytest.mark.parametrize("name", ["safety-classifier", "model-routing", "node-project"])
def test_validate_examples(name: str) -> None:
    result = runner.invoke(cli.app, ["validate", str(EXAMPLES / name)])
    assert result.exit_code == 0, result.output
    assert "warning" not in result.output  # synthetic data: no personal data


def test_demo_sizes() -> None:
    for name, low, high in (("safety-classifier", 60, 100), ("model-routing", 60, 100)):
        lines = (EXAMPLES / name / "data.jsonl").read_text("utf-8").splitlines()
        assert low <= len(lines) <= high, name
        tags = [t for line in lines for t in json.loads(line).get("tags", [])]
        assert "borderline" in tags, name


@pytest.mark.parametrize("name", ["safety-classifier", "model-routing"])
def test_all_commands_on_demo_without_key(tmp_path: Path, name: str) -> None:
    suite = str(EXAMPLES / name)
    first = runner.invoke(cli.app, ["run", suite, "--mock", "--label", "a", *store(tmp_path)])
    assert first.exit_code == 0, first.output
    assert runner.invoke(cli.app, ["baseline", "set", "latest", *store(tmp_path)]).exit_code == 0
    second = runner.invoke(cli.app, ["run", suite, "--mock", "--label", "b", *store(tmp_path)])
    assert second.exit_code == 0, second.output
    compared = runner.invoke(cli.app, ["compare", *store(tmp_path)])
    assert compared.exit_code == 0, compared.output
    report = runner.invoke(
        cli.app, ["report", "latest", "-o", str(tmp_path / "r.html"), *store(tmp_path)]
    )
    assert report.exit_code == 0
    assert runner.invoke(cli.app, ["batches", *store(tmp_path)]).exit_code == 0


def test_model_routing_all_sonnet_variant(tmp_path: Path) -> None:
    result = runner.invoke(
        cli.app,
        [
            "run",
            str(EXAMPLES / "model-routing"),
            "--mock",
            *store(tmp_path),
            "--set",
            "target.steps.classify.enabled=false",
            "--set",
            "target.steps.answer.model_by=null",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "skip  scorers.route.pass_rate: scorer `route` is off in this run" in result.output
    assert "scorers.route" not in result.output.split("gates:")[0]
    assert "scorers.quality.pass_rate" in result.output


def _labels() -> dict[str, str]:
    rows = [
        json.loads(line)
        for line in (EXAMPLES / "safety-classifier" / "data.jsonl").read_text("utf-8").splitlines()
    ]
    return {row["input"]: row["expected"] for row in rows}


def test_safety_classifier_real_flow_in_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The batch path end to end, with a fake API that labels correctly."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    labels = _labels()

    def answer(params: dict[str, Any]) -> Any:
        if params.get("system", "").startswith("You are a strict evaluator"):
            return json.dumps({"pass": True, "score": 1, "reason": "one word"})
        return labels[params["messages"][-1]["content"]]

    fake = FakeAnthropic(answer=answer, input_tokens=120, output_tokens=40)
    monkeypatch.setattr(cli, "_HTTP_CLIENT_FACTORY", fake.factory)
    original = cli.RunOptions
    monkeypatch.setattr(
        cli, "RunOptions", lambda **kw: original(http_client_factory=fake.factory, **kw)
    )
    result = runner.invoke(
        cli.app,
        [
            "run",
            str(EXAMPLES / "safety-classifier"),
            *store(tmp_path),
            "--set",
            "run.poll_interval_s=0.001",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "accuracy                  100.0%" in result.output
    assert fake.message_calls == [] and len(fake.batches) == 2  # target, then judge
    assert all("temperature" not in p for p in fake.batch_params)


@needs_node
def test_node_project_request_mode_through_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    def answer(params: dict[str, Any]) -> Any:
        if params.get("system", "").startswith("You are a strict evaluator"):
            return json.dumps({"pass": True, "score": 1, "reason": "grounded"})
        facts = params["messages"][-1]["content"].split("\n\nQuestion:")[0]
        return facts.removeprefix("Facts:\n- ").split("\n- ")[0]

    fake = FakeAnthropic(answer=answer)
    monkeypatch.setattr(cli, "_HTTP_CLIENT_FACTORY", fake.factory)
    original = cli.RunOptions
    monkeypatch.setattr(
        cli, "RunOptions", lambda **kw: original(http_client_factory=fake.factory, **kw)
    )
    result = runner.invoke(
        cli.app,
        [
            "run",
            str(EXAMPLES / "node-project"),
            *store(tmp_path),
            "--set",
            "run.poll_interval_s=0.001",
        ],
    )
    assert result.exit_code == 0, result.output
    assert fake.message_calls == []
    first = fake.batch_params[0]
    assert first["system"].startswith("You are the assistant of Northwind Coffee")


@needs_node
@pytest.mark.parametrize("fake_llm", [False, True])
def test_node_project_without_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_llm: bool
) -> None:
    args = ["run", str(EXAMPLES / "node-project"), "--mock", *store(tmp_path)]
    if fake_llm:
        monkeypatch.setenv("FAKE_LLM", "1")
        args += ["--set", "target.mode=answer"]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert "ok 12" in result.output


def test_python_template_as_command_and_function(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from helpers import claude_suite, run_suite

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    template = ROOT / "templates" / "eval-entry.py"
    fake = FakeAnthropic(answer=lambda p: "model answer")
    suite = claude_suite(target={"type": "command", "command": [sys.executable, str(template)]})
    record = run_suite(tmp_path / "a", suite, [{"id": "a", "input": "q"}], fake=fake)
    assert record.results[0].response.output == "model answer"
    shutil.copy(template, tmp_path / "b_entry.py")
    (tmp_path / "b").mkdir()
    shutil.copy(template, tmp_path / "b" / "eval_entry.py")
    suite = claude_suite(target={"type": "python", "function": "eval_entry:build"})
    record = run_suite(tmp_path / "b", suite, [{"id": "a", "input": "q"}], fake=fake)
    assert record.results[0].response.output == "model answer"
    answer = subprocess.run(
        [sys.executable, str(template)],
        input='{"id": "x", "input": "q"}',
        capture_output=True,
        text=True,
        check=True,
    )
    assert "deterministic answer for x" in answer.stdout


@needs_node
def test_ts_template_runs(tmp_path: Path) -> None:
    template = ROOT / "templates" / "eval-entry.ts"
    request = subprocess.run(
        ["node", str(template)],
        input='{"item": {"id": "a", "input": "q"}, "step": 0, "previous": []}',
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(request.stdout)
    assert data["anthropic_request"]["messages"][0]["content"] == "q"
    assert "temperature" not in data["anthropic_request"]
    done = subprocess.run(
        ["node", str(template)],
        input='{"item": {"id": "a", "input": "q"}, "step": 1, '
        '"previous": [{"step": "main", "text": "hi", "status": "ok"}]}',
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(done.stdout) == {"done": True, "output": "hi"}


def test_workflows() -> None:
    ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text("utf-8")
    ci = yaml.safe_load(ci_text)
    matrix = ci["jobs"]["test"]["strategy"]["matrix"]
    assert set(matrix["os"]) == {"ubuntu-latest", "windows-latest"}
    assert {"3.11", "3.12", "3.13"} <= set(matrix["python"])
    assert "secrets." not in ci_text  # the regular CI never gets a key
    evals_text = (ROOT / ".github" / "workflows" / "evals.yml").read_text("utf-8")
    evals = yaml.safe_load(evals_text)
    triggers = evals[True] if True in evals else evals["on"]  # YAML 1.1 reads `on` as True
    assert set(triggers) == {"workflow_dispatch", "pull_request"}
    # The fast run: only a manual run with the box ticked, off by default, never pull requests.
    fast = triggers["workflow_dispatch"]["inputs"]["fast"]
    assert fast["type"] == "boolean" and fast["default"] is False
    assert "FULL price" in fast["description"]
    fast_env = evals["jobs"]["evals"]["env"]["FAST"]
    assert "github.event_name == 'workflow_dispatch'" in fast_env
    assert "github.event.inputs.fast == 'true'" in fast_env
    assert evals_text.count("--fast") == 1  # one place, guarded by FAST
    assert 'if [ "$FAST" = "true" ]' in evals_text
    # A manual run can take only the first N examples (a cheap check); empty means all.
    limit = triggers["workflow_dispatch"]["inputs"]["limit"]
    assert limit["default"] == ""
    assert evals["jobs"]["evals"]["env"]["LIMIT"] == "${{ github.event.inputs.limit || '' }}"
    assert 'mode+=(--limit "$LIMIT")' in evals_text
    assert "run-evals" in evals["jobs"]["evals"]["if"]
    assert evals["jobs"]["evals"]["timeout-minutes"] == 120
    assert evals["permissions"]["pull-requests"] == "write"


LINK = re.compile(r"""(?:href|src)\s*=\s*["']([^"']+)["']""", re.IGNORECASE)


def test_site_uses_relative_paths_only() -> None:
    site = ROOT / "site"
    html = (site / "index.html").read_text("utf-8")
    for target in LINK.findall(html):
        assert not target.startswith("/"), target  # must work under /evals/
        if target.startswith("#"):
            assert f'id="{target[1:]}"' in html, target  # an in-page anchor needs its target
        elif target.startswith("http"):
            assert target.startswith("https://github.com/"), target  # only an outgoing link
        else:
            assert (site / target).exists(), target
    assert "<script" not in html
    demo = (site / "demo" / "report.html").read_text("utf-8")
    assert 'id="demo-note"' in demo
    assert not [t for t in LINK.findall(demo) if t.startswith(("http", "//", "/"))]
    for text in (html, demo):
        assert "/root" not in text and "/tmp" not in text


def test_gitignore_keeps_demo_report_and_hides_secrets() -> None:
    def ignored(path: str) -> bool:
        return (
            subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT, check=False).returncode
            == 0
        )

    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    assert not ignored("site/demo/report.html")
    for path in ("report.html", ".env", ".tcevals/runs/x.json", ".venv/x", "dist/x.whl"):
        assert ignored(path), path
