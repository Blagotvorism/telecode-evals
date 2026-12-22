from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any

import pytest
import yaml


def write_suite(
    folder: Path,
    suite: dict[str, Any],
    items: list[dict[str, Any]] | None = None,
    extra_files: dict[str, str] | None = None,
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    data = (
        items
        if items is not None
        else [
            {"id": "a", "input": "hello", "expected": "safe"},
            {"id": "b", "input": "harm", "expected": "unsafe"},
        ]
    )
    (folder / "data.jsonl").write_text(
        "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in data), encoding="utf-8"
    )
    for name, content in (extra_files or {}).items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    path = folder / "suite.yaml"
    path.write_text(yaml.safe_dump(suite, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def basic_suite(**overrides: Any) -> dict[str, Any]:
    suite: dict[str, Any] = {
        "name": "demo",
        "dataset": "data.jsonl",
        "target": {"type": "mock"},
        "scorers": [{"type": "classification", "labels": ["safe", "unsafe"]}],
    }
    suite.update(overrides)
    return suite


class NetworkBlocked(RuntimeError):
    """A test tried to open a real network connection."""


def _blocked(*_args: Any, **_kwargs: Any) -> Any:
    raise NetworkBlocked("network access is blocked in tests — fake the transport instead")


_LOOPBACK = {"127.0.0.1", "::1"}
_FAKE_API_PORT = 9  # ANTHROPIC_BASE_URL below: SDK traffic that is not faked stays blocked
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex


def _is_local_pair(address: Any) -> bool:
    """Loopback connections are local, e.g. Windows asyncio builds its self-pipe this way."""
    return (
        isinstance(address, tuple)
        and len(address) >= 2
        and address[0] in _LOOPBACK
        and address[1] != _FAKE_API_PORT
    )


def _guarded_connect(self: socket.socket, address: Any) -> None:
    if not _is_local_pair(address):
        _blocked()
    _real_connect(self, address)


def _guarded_connect_ex(self: socket.socket, address: Any) -> int:
    if not _is_local_pair(address):
        _blocked()
    return _real_connect_ex(self, address)


@pytest.fixture(autouse=True)
def _no_real_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Tests never see real API keys, never reach the network, never write outside tmp."""
    for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(key, raising=False)
    # Any SDK request that is not faked goes to a closed local port, and sockets are blocked.
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _guarded_connect_ex)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.chdir(tmp_path)
