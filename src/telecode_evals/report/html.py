"""Self-contained HTML report (SPEC §9): no external resources, inline SVG, plain-JS filters."""

from __future__ import annotations

import json
from html import escape
from typing import Any

from jinja2 import Environment, PackageLoader, select_autoescape

from telecode_evals.compare import Comparison
from telecode_evals.records import RunRecord, UnitResult
from telecode_evals.summary import MODE_TEXT, metric_rows

_ENV = Environment(
    loader=PackageLoader("telecode_evals", "report/templates"),
    autoescape=select_autoescape(["html", "j2"]),
    trim_blocks=True,
    lstrip_blocks=True,
)


def _pretty(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2)


def bar_chart(rows: list[tuple[str, float | None]], width: int = 520) -> str:
    """Horizontal bars for rates 0..1 (inline SVG)."""
    height = 26 * len(rows) + 8
    label_w = 210
    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Pass rate per scorer" xmlns="http://www.w3.org/2000/svg">'
    ]
    for index, (label, value) in enumerate(rows):
        y = 6 + index * 26
        span = (width - label_w - 60) * (value or 0.0)
        text = "—" if value is None else f"{value * 100:.1f}%"
        parts.append(
            f'<text x="0" y="{y + 14}" class="axis">{escape(label)}</text>'
            f'<rect x="{label_w}" y="{y}" width="{width - label_w - 60}" height="18" '
            f'class="track"/><rect x="{label_w}" y="{y}" width="{span:.1f}" height="18" '
            f'class="bar"/><text x="{width - 54}" y="{y + 14}" class="value">{text}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def latency_histogram(values: list[float], width: int = 520, height: int = 160) -> str:
    if not values:
        return ""
    bins = 12
    low, high = min(values), max(values)
    step = (high - low) / bins or 1.0
    counts = [0] * bins
    for value in values:
        counts[min(int((value - low) / step), bins - 1)] += 1
    top = max(counts) or 1
    bar_w = (width - 40) / bins
    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height + 24}" role="img" '
        f'aria-label="Latency distribution" xmlns="http://www.w3.org/2000/svg">'
    ]
    for index, count in enumerate(counts):
        h = (height - 10) * count / top
        x = 20 + index * bar_w
        parts.append(
            f'<rect x="{x + 1:.1f}" y="{height - h:.1f}" width="{bar_w - 2:.1f}" '
            f'height="{h:.1f}" class="bar"><title>{count}</title></rect>'
        )
    parts.append(
        f'<text x="20" y="{height + 18}" class="axis">{low:.0f} ms</text>'
        f'<text x="{width - 20}" y="{height + 18}" class="axis" text-anchor="end">'
        f"{high:.0f} ms</text></svg>"
    )
    return "".join(parts)


def _unit_view(unit: UnitResult, primary: str, broke: set[str]) -> dict[str, Any]:
    response = unit.response
    main = unit.scores.get(primary)
    verdicts = []
    for name, score in unit.scores.items():
        verdicts.append(
            {
                "name": name,
                "passed": score.passed,
                "value": score.value,
                "error": score.error,
                "reason": score.details.get("reason"),
                "details": {k: v for k, v in score.details.items() if k != "reason"},
            }
        )
    status = response.status
    passed = bool(main and main.passed) and status == "ok"
    return {
        "id": unit.item_id,
        "repeat": unit.repeat,
        "tags": unit.tags,
        "status": status,
        "passed": passed,
        "broke": unit.item_id in broke,
        "input": _pretty(unit.input),
        "context": _pretty(unit.context),
        "expected": _pretty(unit.expected),
        "answer": _pretty(response.output),
        "steps": response.steps,
        "error": response.error,
        "refusal_category": response.refusal_category,
        "cost": unit.cost_usd,
        "latency": response.latency_ms,
        "cached": response.cached,
        "verdicts": verdicts,
    }


def render_html(record: RunRecord, comparison: Comparison | None = None, demo: bool = False) -> str:
    metrics = record.metrics
    primary = metrics.get("primary_scorer", "")
    broke = set(comparison.broke) if comparison else set()
    scorer_rows = [
        (name, entry.get("pass_rate")) for name, entry in metrics.get("scorers", {}).items()
    ]
    classifications = [
        (name, entry["classification"])
        for name, entry in metrics.get("scorers", {}).items()
        if entry.get("classification")
    ]
    latencies = [u.response.latency_ms for u in record.results if u.response.latency_ms is not None]
    template = _ENV.get_template("report.html.j2")
    return template.render(
        record=record,
        mode_text=MODE_TEXT[record.mode],
        rows=metric_rows(metrics),
        scorer_chart=bar_chart(scorer_rows) if scorer_rows else "",
        latency_chart=latency_histogram(latencies),
        classifications=classifications,
        comparison=comparison,
        units=[_unit_view(u, primary, broke) for u in record.results],
        tags=metrics.get("tags", {}),
        demo=demo or record.mode == "mock",
        gates=record.gates if comparison is None else [g.model_dump() for g in comparison.gates],
        pct=lambda v: "—" if v is None else f"{v * 100:.1f}%",
        num=lambda v: "—" if v is None else f"{v:.3f}",
        usd=lambda v: "—" if v is None else f"${v:.6f}",
    )
