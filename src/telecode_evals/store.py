"""Run storage behind the ``RunStore`` interface; the file implementation (SPEC §8, §11)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Protocol

from telecode_evals.records import RunRecord


class RunNotFound(LookupError):
    pass


class RunStore(Protocol):
    def save(self, record: RunRecord) -> str: ...

    def load(self, ref: str, suite: str | None = None) -> RunRecord: ...

    def list_runs(self, suite: str | None = None) -> list[RunRecord]: ...

    def set_baseline(self, record: RunRecord) -> None: ...

    def baseline(self, suite: str) -> RunRecord | None: ...


class FileRunStore:
    """``<store>/runs/<suite>/<id>.json`` and ``<store>/baselines/<suite>.json``."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _run_path(self, suite: str, run_id: str) -> Path:
        return self.root / "runs" / suite / f"{run_id}.json"

    def save(self, record: RunRecord) -> str:
        path = self._run_path(record.suite, record.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, path)
        return str(path)

    def _read(self, path: Path) -> RunRecord:
        try:
            return RunRecord.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RunNotFound(f"cannot read run {path}: {exc}") from exc

    def list_runs(self, suite: str | None = None) -> list[RunRecord]:
        base = self.root / "runs"
        pattern = f"{suite}/*.json" if suite else "*/*.json"
        records = [self._read(p) for p in sorted(base.glob(pattern))]
        return sorted(records, key=lambda r: (r.created_at, r.id))

    def load(self, ref: str, suite: str | None = None) -> RunRecord:
        """A run by file path, id (or unique id prefix), or ``latest``."""
        path = Path(ref)
        if ref.endswith(".json") and path.is_file():
            return self._read(path)
        runs = self.list_runs(suite)
        if ref == "latest":
            if not runs:
                raise RunNotFound("no runs yet — start with `tcevals run <suite>`")
            return runs[-1]
        if ref == "baseline":
            if suite is None:
                names = {r.suite for r in runs}
                if len(names) != 1:
                    raise RunNotFound("several suites: name the run explicitly")
                suite = names.pop()
            baseline = self.baseline(suite)
            if baseline is None:
                raise RunNotFound(f"no baseline for `{suite}` — use `tcevals baseline set <run>`")
            return baseline
        matches = [r for r in runs if r.id == ref or r.id.startswith(ref)]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise RunNotFound(f"run not found: {ref}")
        raise RunNotFound(f"`{ref}` matches several runs: {', '.join(r.id for r in matches)}")

    def set_baseline(self, record: RunRecord) -> None:
        path = self.root / "baselines" / f"{record.suite}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"run_id": record.id}, ensure_ascii=False), encoding="utf-8")

    def baseline(self, suite: str) -> RunRecord | None:
        path = self.root / "baselines" / f"{suite}.json"
        if not path.is_file():
            return None
        run_id = json.loads(path.read_text(encoding="utf-8")).get("run_id", "")
        file = self._run_path(suite, run_id)
        return self._read(file) if file.is_file() else None
