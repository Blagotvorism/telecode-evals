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
    typer.echo(f"run {record.id}  suite={record.suite}  mode: {MODE_TEXT[record.mode]}")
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
