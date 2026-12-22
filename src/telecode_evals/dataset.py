"""Loading and validation of JSONL datasets (SPEC §4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from telecode_evals.pii import find_pii


class DatasetError(Exception):
    """Invalid dataset (CLI exit code 2)."""


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str
    content: str

    @field_validator("role")
    @classmethod
    def _role(cls, value: str) -> str:
        if value not in {"user", "assistant"}:
            raise ValueError("message role must be `user` or `assistant`")
        return value


class Item(BaseModel):
    """One evaluation example."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    input: str | dict[str, Any] | list[Message]
    expected: Any = None
    context: str | list[str] | None = None
    tags: list[str] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id", mode="before")
    @classmethod
    def _id_to_str(cls, value: Any) -> Any:
        return str(value) if isinstance(value, int) else value

    @field_validator("input")
    @classmethod
    def _dialog(cls, value: Any) -> Any:
        if isinstance(value, list):
            if not value:
                raise ValueError("dialog input must not be empty")
            if value[-1].role != "user":
                raise ValueError(
                    "dialog input must end with a user message (assistant prefill is not supported)"
                )
        return value

    @property
    def is_dialog(self) -> bool:
        return isinstance(self.input, list)

    def input_text(self) -> str:
        """The input as plain text (for templates, hashing and PII checks)."""
        if isinstance(self.input, str):
            return self.input
        if isinstance(self.input, list):
            return "\n".join(f"{m.role}: {m.content}" for m in self.input)
        return json.dumps(self.input, ensure_ascii=False, sort_keys=True)

    def context_text(self) -> str:
        if self.context is None:
            return ""
        if isinstance(self.context, list):
            return "\n\n".join(self.context)
        return self.context

    def to_public(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def load_dataset(path: str | Path) -> list[Item]:
    """Read a JSONL file. Errors carry the line number. Raises :class:`DatasetError`."""
    file = Path(path)
    if not file.is_file():
        raise DatasetError(f"dataset not found: {file}")
    items: list[Item] = []
    seen: dict[str, int] = {}
    errors: list[str] = []
    with file.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"line {number}: invalid JSON: {exc.msg}")
                continue
            if not isinstance(data, dict):
                errors.append(f"line {number}: expected a JSON object")
                continue
            try:
                item = Item.model_validate(data)
            except ValidationError as exc:
                for err in exc.errors():
                    loc = ".".join(str(p) for p in err["loc"]) or "(root)"
                    msg = err["msg"].removeprefix("Value error, ")
                    errors.append(f"line {number}: {loc}: {msg}")
                continue
            if item.id in seen:
                errors.append(
                    f"line {number}: duplicate id `{item.id}` (first seen on line {seen[item.id]})"
                )
                continue
            seen[item.id] = number
            items.append(item)
    if errors:
        raise DatasetError(f"{file}: invalid dataset\n" + "\n".join(f"  - {e}" for e in errors))
    if not items:
        raise DatasetError(f"{file}: the dataset is empty")
    return items


def pii_warnings(items: list[Item]) -> list[str]:
    """Warn about phones and e-mails in inputs, expected answers and context."""
    warnings: list[str] = []
    for item in items:
        parts = [item.input_text(), item.context_text()]
        if isinstance(item.expected, str):
            parts.append(item.expected)
        kinds = sorted({kind for part in parts for kind in find_pii(part)})
        if kinds:
            warnings.append(f"item `{item.id}`: looks like personal data ({', '.join(kinds)})")
    return warnings
