"""Reports: self-contained HTML and Markdown (SPEC §9)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from telecode_evals.compare import Comparison
from telecode_evals.records import RunRecord
from telecode_evals.report.html import render_html
from telecode_evals.report.markdown import render_markdown

Format = Literal["html", "md"]


def write_report(
    record: RunRecord,
    path: Path,
    fmt: Format | None = None,
    comparison: Comparison | None = None,
) -> Path:
    chosen: Format = fmt or ("md" if path.suffix.lower() in (".md", ".markdown") else "html")
    text = (
        render_markdown(record, comparison) if chosen == "md" else render_html(record, comparison)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


__all__ = ["Format", "render_html", "render_markdown", "write_report"]
