"""Jinja2 rendering of prompts and request bodies (SPEC §4: input, context, meta)."""

from __future__ import annotations

from typing import Any

from jinja2 import Environment, StrictUndefined, TemplateError

from telecode_evals.dataset import Item

_ENV = Environment(undefined=StrictUndefined, autoescape=False, keep_trailing_newline=True)


class TemplateRenderError(ValueError):
    """The prompt template could not be rendered for an example."""


def item_vars(item: Item, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    variables: dict[str, Any] = {
        "input": item.input if isinstance(item.input, str | dict) else item.input_text(),
        "context": item.context_text(),
        "meta": item.meta,
        "id": item.id,
        "tags": item.tags,
    }
    if extra:
        variables.update(extra)
    return variables


def render(template: str, variables: dict[str, Any]) -> str:
    try:
        return _ENV.from_string(template).render(**variables)
    except TemplateError as exc:
        raise TemplateRenderError(f"prompt template: {exc}") from exc


def render_value(value: Any, variables: dict[str, Any]) -> Any:
    """Render every string inside a JSON-like value (http body templates)."""
    if isinstance(value, str):
        return render(value, variables)
    if isinstance(value, list):
        return [render_value(v, variables) for v in value]
    if isinstance(value, dict):
        return {k: render_value(v, variables) for k, v in value.items()}
    return value
