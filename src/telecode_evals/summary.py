"""Short console summary of a run."""

from __future__ import annotations

from collections import Counter

import typer

from telecode_evals.records import RunRecord

MODE_TEXT = {
    "batch": "batch (Message Batches API, half price)",
    "fast": "FAST RUN — regular API calls, full price",
    "mock": "mock (no model calls)",
}


def print_summary(record: RunRecord) -> None:
    statuses = Counter(r.response.status for r in record.results)
    typer.echo(f"run {record.id}  suite={record.suite}  mode: {MODE_TEXT[record.mode]}")
    typer.echo(
        "answers: "
        + ", ".join(f"{name} {count}" for name, count in sorted(statuses.items()))
        + f"  | from cache: {sum(1 for r in record.results if r.response.cached)}"
    )
    if record.batch_ids:
        typer.echo(f"batches: {len(record.batch_ids)}")
    typer.echo(f"spent on API calls: ${record.spent_usd:.6f}")
    for warning in record.warnings:
        typer.secho(f"warning: {warning}", fg=typer.colors.YELLOW)
    if record.status == "interrupted":
        typer.secho(f"run interrupted — {record.interrupted_reason}", fg=typer.colors.RED)
