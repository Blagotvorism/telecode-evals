"""Console summary of a run: mode, answers, metrics table."""

from __future__ import annotations

from collections import Counter
from typing import Any

import typer

from telecode_evals.records import RunRecord

MODE_TEXT = {
    "batch": "batch (Message Batches API, half price)",
    "fast": "FAST RUN — regular API calls, full price",
    "mock": "mock (no model calls)",
}


def mode_text(record: RunRecord) -> str:
    """The run mode; a batch-mode run that needed no Anthropic request says so."""
    if record.mode == "batch" and record.api_requests == 0:
        return "no Anthropic API requests (the target answered itself)"
    return MODE_TEXT[record.mode]


def fmt_rate(value: Any) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def fmt_usd(value: Any) -> str:
    return "—" if value is None else f"${value:.6f}"


def fmt_ms(value: Any) -> str:
    return "—" if value is None else f"{value:.0f} ms"


def metric_rows(metrics: dict[str, Any]) -> list[tuple[str, str]]:
    rows = [
        ("accuracy", fmt_rate(metrics.get("accuracy"))),
        ("critical_rate", fmt_rate(metrics.get("critical_rate"))),
        ("error_rate", fmt_rate(metrics.get("error_rate"))),
        ("refusal_rate", fmt_rate(metrics.get("refusal_rate"))),
    ]
    for name, entry in metrics.get("scorers", {}).items():
        rows.append((f"scorers.{name}.pass_rate", fmt_rate(entry.get("pass_rate"))))
        classification = entry.get("classification")
        if classification and classification.get("macro_f1") is not None:
            rows.append((f"scorers.{name}.macro_f1", f"{classification['macro_f1']:.3f}"))
        ranking = entry.get("ranking")
        if ranking:
            for key in ("hit_at_k", "precision_at_k", "mrr"):
                value = ranking.get(key)
                rows.append((f"scorers.{name}.{key}", "—" if value is None else f"{value:.3f}"))
    rows += [
        ("cost_total_usd", fmt_usd(metrics.get("cost_total_usd"))),
        ("cost_per_item_usd", fmt_usd(metrics.get("cost_per_item_usd"))),
        ("judge_spent_usd", fmt_usd(metrics.get("judge_spent_usd"))),
        ("latency_p50_ms", fmt_ms(metrics.get("latency_p50_ms"))),
        ("latency_p95_ms", fmt_ms(metrics.get("latency_p95_ms"))),
    ]
    stability = metrics.get("stability")
    if stability:
        rows.append(("stable_share", fmt_rate(stability.get("stable_share"))))
    return rows


def print_summary(record: RunRecord) -> None:
    statuses = Counter(r.response.status for r in record.results)
    typer.echo(f"run {record.id}  suite={record.suite}  mode: {mode_text(record)}")
    typer.echo(
        "answers: "
        + ", ".join(f"{name} {count}" for name, count in sorted(statuses.items()))
        + f"  | from cache: {sum(1 for r in record.results if r.response.cached)}"
    )
    if record.batch_ids:
        wait = f", waited {record.batch_wait_s:.0f} s" if record.batch_wait_s else ""
        typer.echo(f"batches: {len(record.batch_ids)}{wait}")
    typer.echo(f"spent on API calls: ${record.spent_usd:.6f}")
    if record.metrics:
        rows = metric_rows(record.metrics)
        width = max(len(name) for name, _ in rows)
        for name, value in rows:
            typer.echo(f"  {name.ljust(width)}  {value}")
    for warning in record.warnings:
        typer.secho(f"warning: {warning}", fg=typer.colors.YELLOW)
    if record.status == "interrupted":
        typer.secho(f"run interrupted — {record.interrupted_reason}", fg=typer.colors.RED)


def print_gates(gates: list[Any]) -> None:
    if not gates:
        return
    typer.echo("gates:")
    for gate in gates:
        if gate.skipped:
            typer.secho(f"  skip  {gate.name}: {gate.message}", fg=typer.colors.YELLOW)
        elif gate.ok:
            value = "—" if gate.value is None else f"{gate.value:.4g}"
            typer.secho(f"  pass  {gate.name} = {value} ({gate.bound})", fg=typer.colors.GREEN)
        else:
            typer.secho(f"  FAIL  {gate.name}: {gate.message}", fg=typer.colors.RED)


def _fmt(metric: str, value: float | None) -> str:
    if value is None:
        return "—"
    if metric.endswith("_usd"):
        return f"${value:.6f}"
    if metric.endswith("_ms"):
        return f"{value:.0f} ms"
    return f"{value * 100:.1f}%"


def _fmt_delta(metric: str, value: float | None) -> str:
    if value is None:
        return "—"
    sign = "+" if value > 0 else ""
    if metric.endswith("_usd"):
        return f"{sign}${value:.6f}"
    if metric.endswith("_ms"):
        return f"{sign}{value:.0f} ms"
    return f"{sign}{value * 100:.1f} pp"


def print_comparison(comparison: Any) -> None:
    a = comparison.label_a or comparison.run_a
    b = comparison.label_b or comparison.run_b
    typer.echo(f"compare  A: {a}  →  B: {b}")
    width = max(len(d.metric) for d in comparison.deltas)
    for delta in comparison.deltas:
        color = None
        if delta.better is True:
            color = typer.colors.GREEN
        elif delta.better is False:
            color = typer.colors.RED
        line = (
            f"  {delta.metric.ljust(width)}  {_fmt(delta.metric, delta.a):>12}  "
            f"{_fmt(delta.metric, delta.b):>12}  {_fmt_delta(delta.metric, delta.delta):>12}"
        )
        typer.secho(line, fg=color)
    for title, items, color in (
        ("broke (passed → failed)", comparison.broke, typer.colors.RED),
        ("fixed (failed → passed)", comparison.fixed, typer.colors.GREEN),
        ("still failing", comparison.still_failing, None),
    ):
        if items:
            typer.secho(f"{title}: {len(items)} — {', '.join(items[:20])}", fg=color)
    for warning in comparison.warnings:
        typer.secho(f"warning: {warning}", fg=typer.colors.YELLOW)
    print_gates(comparison.gates)
