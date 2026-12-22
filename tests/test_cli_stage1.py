from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from conftest import basic_suite, write_suite
from telecode_evals import __version__
from telecode_evals.cli import app, main

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_init_then_validate(tmp_path: Path) -> None:
    result = runner.invoke(app, ["init", "evals"])
    assert result.exit_code == 0, result.output
    assert "created" in result.output
    gitignore = (tmp_path / ".gitignore").read_text(encoding="utf-8")
    assert ".tcevals/" in gitignore and ".env" in gitignore
    again = runner.invoke(app, ["init", "evals"])
    assert "nothing overwritten" in again.output
    assert (tmp_path / ".gitignore").read_text(encoding="utf-8").count(".tcevals/") == 1
    check = runner.invoke(app, ["validate", "evals/suite.yaml"])
    assert check.exit_code == 0, check.output
    assert "ok: evals" in check.output


def test_init_appends_to_existing_gitignore(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("node_modules/", encoding="utf-8")
    runner.invoke(app, ["init", "x"])
    lines = (tmp_path / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert lines == ["node_modules/", ".tcevals/", ".env"]


def test_validate_errors_exit_2(tmp_path: Path) -> None:
    path = write_suite(tmp_path / "s", basic_suite(target={"type": "anthropic", "temperature": 0}))
    result = runner.invoke(app, ["validate", str(path)])
    assert result.exit_code == 2
    missing = write_suite(
        tmp_path / "m", basic_suite(target={"type": "anthropic", "system_file": "nope.md"})
    )
    result = runner.invoke(app, ["validate", str(missing)])
    assert result.exit_code == 2
    assert "system_file not found" in result.output


def test_validate_warns_about_pii(tmp_path: Path) -> None:
    path = write_suite(
        tmp_path / "s",
        basic_suite(),
        items=[{"id": "a", "input": "my mail is a@b.io", "expected": "safe"}],
    )
    result = runner.invoke(app, ["validate", str(path), "--set", "name=renamed"])
    assert result.exit_code == 0
    assert "warning: item `a`" in result.output
    assert "renamed" in result.output


def test_validate_checks_referenced_files(tmp_path: Path) -> None:
    suite = basic_suite(
        target={"type": "chain", "steps": {"a": {"system_file": "a.md"}}},
        scorers=[
            {"type": "json_schema", "schema_file": "schema.json"},
            {"type": "command", "command": ["true"], "cwd": "checks"},
        ],
    )
    path = write_suite(tmp_path / "s", suite, extra_files={"a.md": "sys"})
    result = runner.invoke(app, ["validate", str(path)])
    assert result.exit_code == 2 and "schema_file" in result.output
    (tmp_path / "s" / "schema.json").write_text("{}", encoding="utf-8")
    result = runner.invoke(app, ["validate", str(path)])
    assert result.exit_code == 2 and "cwd" in result.output
    (tmp_path / "s" / "checks").mkdir()
    assert runner.invoke(app, ["validate", str(path)]).exit_code == 0
    cmd = write_suite(
        tmp_path / "c", basic_suite(target={"type": "command", "command": ["x"], "cwd": "no"})
    )
    assert runner.invoke(app, ["validate", str(cmd)]).exit_code == 2


def test_main_loads_dotenv(tmp_path: Path, monkeypatch: object) -> None:
    import os
    import sys

    (tmp_path / ".env").write_text("TCEVALS_TEST_VALUE=42\n", encoding="utf-8")
    old = sys.argv
    sys.argv = ["tcevals", "--version"]
    try:
        try:
            main()
        except SystemExit as exc:
            assert exc.code == 0
    finally:
        sys.argv = old
    assert os.environ.pop("TCEVALS_TEST_VALUE") == "42"


def test_network_is_blocked_in_tests() -> None:
    import socket

    import pytest

    with pytest.raises(RuntimeError, match="blocked"):
        socket.create_connection(("api.anthropic.com", 443))
    with pytest.raises(RuntimeError, match="blocked"):
        socket.socket().connect(("192.0.2.1", 443))
    with pytest.raises(RuntimeError, match="blocked"):
        socket.socket().connect(("127.0.0.1", 9))  # the fake API address


def test_loopback_pair_is_allowed_in_tests() -> None:
    """Windows asyncio connects a socket pair over 127.0.0.1; the guard must let it through."""
    import socket

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    client = socket.socket()
    client.connect(server.getsockname())
    peer, _ = server.accept()
    client.sendall(b"ok")
    assert peer.recv(2) == b"ok"
    for sock in (peer, client, server):
        sock.close()
