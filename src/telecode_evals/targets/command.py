"""``command`` target: the main way to plug in a project in any language (SPEC §5).

* ``request`` mode (default): the entry point builds a Claude request with the project's own
  code and prints ``{"anthropic_request": {...}}``; the engine sends it in a batch (or with
  ``--fast``). Multi-step logic receives ``{item, step, previous}`` and answers with the next
  request or ``{"done": true, "output": ...}``.
* ``answer`` mode: the entry point runs the logic itself and prints the answer.

Every call gets ``TCEVALS_REPEAT`` (0, 1, …) in its environment; under ``--mock`` also
``TCEVALS_MOCK=1`` — an entry point that calls a model itself should then fake the answer.

The command is a list of arguments started without a shell; the program is resolved with
``shutil.which`` so ``npx.cmd``/``npm.cmd`` work on Windows. stdin/stdout are UTF-8.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from telecode_evals.config import CommandTarget, LoadedSuite
from telecode_evals.dataset import Item
from telecode_evals.targets.base import (
    ClaudeRequest,
    Done,
    RequestError,
    StepResult,
    validate_request_params,
)
from telecode_evals.targets.usage import parse_usage


class CommandFailed(RuntimeError):
    """The process failed, timed out or printed something unusable."""


def resolve_program(argv: list[str], cwd: Path) -> list[str]:
    program = argv[0]
    local = cwd / program
    if os.sep in program or "/" in program:
        return [str(local if local.exists() else Path(program)), *argv[1:]]
    found = shutil.which(program)
    return [found or program, *argv[1:]]


def child_env(extra: dict[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.update(extra)
    return env


async def run_process(
    argv: list[str], cwd: Path, env: dict[str, str], payload: str, timeout_s: float
) -> str:
    """Run without a shell, send ``payload`` to stdin, return stdout (UTF-8)."""
    try:
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        raise CommandFailed(f"cannot start {argv[0]!r}: {exc}") from exc
    try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate(payload.encode("utf-8")), timeout=timeout_s
        )
    except TimeoutError as exc:
        process.kill()
        await process.wait()
        raise CommandFailed(f"timed out after {timeout_s:g} s") from exc
    if process.returncode != 0:
        detail = stderr.decode("utf-8", errors="replace").strip()[-2000:]
        raise CommandFailed(f"exit code {process.returncode}: {detail or '(no stderr)'}")
    return stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")


def parse_answer(stdout: str) -> dict[str, Any]:
    """JSON object, or plain text as ``{"output": text}``."""
    text = stdout.strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return {"output": stdout.rstrip("\n")}
        if isinstance(data, dict):
            return data
    return {"output": stdout.rstrip("\n")}


class CommandTargetImpl:
    def __init__(self, config: CommandTarget, loaded: LoadedSuite) -> None:
        self.config = config
        self.cwd = loaded.resolve(config.cwd) if config.cwd else loaded.base_dir
        self.argv = resolve_program(config.command, self.cwd)
        self.env = child_env(config.env)

    async def _call(self, payload: dict[str, Any], repeat: int) -> tuple[dict[str, Any], float]:
        started = time.perf_counter()
        env = dict(self.env)
        # the repeat number (0, 1, …): an entry point that answers itself can keep repeats apart
        env["TCEVALS_REPEAT"] = str(repeat)
        if os.environ.get("TCEVALS_MOCK") == "1":
            env["TCEVALS_MOCK"] = "1"
        stdout = await run_process(
            self.argv,
            self.cwd,
            env,
            json.dumps(payload, ensure_ascii=False),
            self.config.timeout_s,
        )
        return parse_answer(stdout), (time.perf_counter() - started) * 1000

    async def build_request(
        self, item: Item, repeat: int, previous: list[StepResult]
    ) -> ClaudeRequest | Done:
        try:
            if self.config.mode == "answer":
                data, latency = await self._call(item.to_public(), repeat)
                return _done(data, latency)
            payload = {
                "item": item.to_public(),
                "repeat": repeat,
                "step": len(previous),
                "previous": [r.model_dump(mode="json", exclude={"usage"}) for r in previous],
            }
            data, latency = await self._call(payload, repeat)
        except CommandFailed as exc:
            return Done(output="", status="error", error=f"command: {exc}")
        if "anthropic_request" in data:
            try:
                params = validate_request_params(data["anthropic_request"], "entry point")
            except RequestError as exc:
                return Done(output="", status="error", error=str(exc))
            step = str(data.get("step") or f"step{len(previous) + 1}")
            return ClaudeRequest(params=params, step=step, repeat=repeat)
        if data.get("done") or not previous:
            done = _done(data, latency if not previous else None)
            if previous:
                done.usage = []
            return done
        return Done(output=previous[-1].text)


def _done(data: dict[str, Any], latency: float | None) -> Done:
    if data.get("error"):
        return Done(output="", status="error", error=f"entry point: {data['error']}")
    usage = parse_usage(data)
    return Done(output=data.get("output", ""), usage=usage, latency_ms=latency)
