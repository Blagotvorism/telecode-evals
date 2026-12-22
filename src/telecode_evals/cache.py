"""Response cache in ``.tcevals/cache/`` keyed by the request hash (SPEC §7)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

M = TypeVar("M", bound=BaseModel)


class ResponseCache:
    def __init__(self, root: Path, enabled: bool = True) -> None:
        self.root = root / "cache"
        self.enabled = enabled
        self.hits = 0

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str, model: type[M]) -> M | None:
        if not self.enabled:
            return None
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            value = model.model_validate(json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, OSError):
            return None
        self.hits += 1
        return value

    def put(self, key: str, value: BaseModel) -> None:
        if not self.enabled:
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(value.model_dump_json(), encoding="utf-8")
        os.replace(tmp, path)
