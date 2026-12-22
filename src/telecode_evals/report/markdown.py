"""Compact Markdown summary for a pull request comment (SPEC §9)."""

from __future__ import annotations

from telecode_evals.compare import Comparison
from telecode_evals.records import RunRecord
from telecode_evals.summary import MODE_TEXT, metric_rows

MARKER = "<!-- telecode-evals -->"


def _fmt(value: float | None, metric: str) -> str:
    if value is None:
        return "—"
    if metric.endswith("_usd"):
        return f"${value:.6f}"
    if metric.endswith("_ms"):
        return f"{value:.0f} ms"
    return f"{value * 100:.1f}%"


def _delta(value: float | None, metric: str, better: bool | None) -> str:
    if value is None:
        return "—"
    icon = " ✅" if better is True else " 🔻" if better is False else ""
    if metric.endswith("_usd"):
        return f"{value:+.6f}{icon}"
    if metric.endswith("_ms"):
        return f"{value:+.0f} ms{icon}"
    return f"{value * 100:+.1f} pp{icon}"


def render_markdown(record: RunRecord, comparison: Comparison | None = None) -> str:
    lines = [MARKER, f"### Telecode Evals · `{record.suite}`", ""]
    lines.append(
        f"Run `{record.id}`{f' ({record.label})' if record.label else ''} · "
        f"mode: {MODE_TEXT[record.mode]}"
    )
    if record.status == "interrupted":
        lines.append(f"\n> ⚠️ Run interrupted: {record.interrupted_reason}")
    if record.mode == "mock":
        lines.append("\n> Demo data: produced without model calls (`--mock`).")
    lines.append("")
    if comparison is not None:
        ref = comparison.label_a or comparison.run_a
        lines += [f"| metric | baseline ({ref}) | this run | Δ |", "|---|---:|---:|---:|"]
        for d in comparison.deltas:
            lines.append(
                f"| {d.metric} | {_fmt(d.a, d.metric)} | {_fmt(d.b, d.metric)} | "
                f"{_delta(d.delta, d.metric, d.better)} |"
            )
        lines.append("")
        lines.append(
            f"**Broke:** {len(comparison.broke)} · **fixed:** {len(comparison.fixed)} · "
            f"still failing: {len(comparison.still_failing)}"
        )
        if comparison.broke:
            shown = ", ".join(f"`{i}`" for i in comparison.broke[:15])
            more = " …" if len(comparison.broke) > 15 else ""
            lines.append(f"\nBroken examples: {shown}{more}")
        gates = [g.model_dump() for g in comparison.gates]
    else:
        lines += ["| metric | value |", "|---|---:|"]
        lines += [f"| {name} | {value} |" for name, value in metric_rows(record.metrics)]
        gates = record.gates
    if gates:
        lines += ["", "**Gates**", ""]
        for gate in gates:
            if gate["skipped"]:
                lines.append(f"- ⏭️ `{gate['name']}` — {gate['message']}")
            elif gate["ok"]:
                lines.append(f"- ✅ `{gate['name']}` ({gate['bound']})")
            else:
                lines.append(f"- ❌ `{gate['name']}` — {gate['message']}")
    lines += ["", f"Spent on API calls: ${record.spent_usd:.6f}"]
    return "\n".join(lines) + "\n"
