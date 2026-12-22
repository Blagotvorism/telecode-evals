"""Parsing of token usage reported by entry points and python functions."""

from __future__ import annotations

from typing import Any

from telecode_evals.targets.base import Usage


def parse_usage(data: dict[str, Any], default_model: str | None = None) -> list[Usage]:
    """Accept ``usage: [{model, input_tokens, output_tokens}]`` or flat token fields."""
    raw = data.get("usage")
    result: list[Usage] = []
    if isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, dict) and entry.get("model"):
                result.append(
                    Usage(
                        model=str(entry["model"]),
                        input_tokens=int(entry.get("input_tokens") or 0),
                        output_tokens=int(entry.get("output_tokens") or 0),
                        cache_read_tokens=int(entry.get("cache_read_tokens") or 0),
                        batch=bool(entry.get("batch", False)),
                    )
                )
        return result
    model = data.get("model") or default_model
    if model and (data.get("input_tokens") is not None or data.get("output_tokens") is not None):
        result.append(
            Usage(
                model=str(model),
                input_tokens=int(data.get("input_tokens") or 0),
                output_tokens=int(data.get("output_tokens") or 0),
            )
        )
    return result
