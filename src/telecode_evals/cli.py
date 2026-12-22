"""Command line interface ``tcevals`` (SPEC §10)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated, cast

import typer
from dotenv import load_dotenv

from telecode_evals import __version__
from telecode_evals.batch import cancel_batch, describe_states
from telecode_evals.checks import check_suite
from telecode_evals.claude_client import ClaudeUnavailable, HttpClientFactory, make_client
from telecode_evals.compare import GateResult, compare_runs
from telecode_evals.config import ConfigError, load_suite
from telecode_evals.dataset import DatasetError
from telecode_evals.records import RunMode
from telecode_evals.report import Format, render_html, render_markdown, write_report
from telecode_evals.runner import RunOptions, execute
from telecode_evals.scaffold import create_suite, ensure_gitignore
from telecode_evals.store import FileRunStore, RunNotFound
from telecode_evals.summary import print_comparison, print_gates, print_summary

EXIT_OK = 0
EXIT_GATES = 1
EXIT_CONFIG = 2

app = typer.Typer(
    name="tcevals",
    help="Telecode Evals — evaluate LLM systems, compare runs, gate regressions.",
    no_args_is_help=True,
    add_completion=False,
)
baseline_app = typer.Typer(help="Manage the baseline run.", no_args_is_help=True)
batches_app = typer.Typer(help="Pending Message Batches.", invoke_without_command=True)
app.add_typer(baseline_app, name="baseline")
app.add_typer(batches_app, name="batches")


def _echo_error(message: str) -> None:
    typer.secho(message, fg=typer.colors.RED, err=True)


def _not_ready(command: str) -> None:
    _echo_error(f"`tcevals {command}` is not implemented yet in this version.")
    raise typer.Exit(EXIT_GATES)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"tcevals {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version."),
    ] = False,
) -> None:
    """Telecode Evals."""


@app.command()
def init(
    path: Annotated[Path, typer.Argument(help="Folder for the new suite.")] = Path("evals"),
) -> None:
    """Create a suite template and add .tcevals/ and .env to .gitignore."""
    created = create_suite(path)
    added = ensure_gitignore(Path.cwd())
    for file in created:
        typer.echo(f"created {file}")
    if not created:
        typer.echo(f"{path}: suite files already exist, nothing overwritten")
    if added:
        typer.echo(f".gitignore: added {', '.join(added)}")
    typer.echo(f"next: tcevals validate {path / 'suite.yaml'}")


@app.command()
def validate(
    suite: Annotated[Path, typer.Argument(help="Path to suite.yaml or its folder.")],
    set_: Annotated[
        list[str] | None, typer.Option("--set", help="Override a config value: key=value.")
    ] = None,
) -> None:
    """Check the suite config and its dataset."""
    try:
        loaded = load_suite(suite, set_ or [])
        result = check_suite(loaded)
    except (ConfigError, DatasetError) as exc:
        _echo_error(str(exc))
        raise typer.Exit(EXIT_CONFIG) from exc
    for warning in result.warnings:
        typer.secho(f"warning: {warning}", fg=typer.colors.YELLOW)
    s = loaded.suite
    typer.secho(
        f"ok: {s.name} — {len(result.items)} items, target {s.target.type}, "
        f"scorers: {', '.join(s.scorer_names)}",
        fg=typer.colors.GREEN,
    )


@app.command()
def run(
    suite: Annotated[Path, typer.Argument(help="Path to suite.yaml or its folder.")],
    set_: Annotated[
        list[str] | None, typer.Option("--set", help="Override a config value: key=value.")
    ] = None,
    label: Annotated[str | None, typer.Option("--label", help="Name of the run.")] = None,
    limit: Annotated[int | None, typer.Option("--limit", min=1, help="First N items.")] = None,
    tag: Annotated[
        list[str] | None, typer.Option("--tag", help="Only items with this tag.")
    ] = None,
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Ignore cached answers.")] = False,
    mock: Annotated[
        bool, typer.Option("--mock", help="No model calls: answers from the dataset.")
    ] = False,
    fast: Annotated[
        bool,
        typer.Option(
            "--fast",
            help="Fast run: regular API calls, answers at once, FULL price (2x batches).",
        ),
    ] = False,
    store_dir: Annotated[
        Path, typer.Option("--store-dir", help="Where runs, cache and batch state live.")
    ] = Path(".tcevals"),
    report_path: Annotated[
        Path | None, typer.Option("--report", help="Also write a report (.html or .md).")
    ] = None,
) -> None:
    """Run the suite. Claude requests go in Message Batches unless --fast or --mock."""
    if mock and fast:
        _echo_error("--mock and --fast cannot be used together")
        raise typer.Exit(EXIT_CONFIG)
    try:
        loaded = load_suite(suite, set_ or [])
        checked = check_suite(loaded)
    except (ConfigError, DatasetError) as exc:
        _echo_error(str(exc))
        raise typer.Exit(EXIT_CONFIG) from exc
    for warning in checked.warnings:
        typer.secho(f"warning: {warning}", fg=typer.colors.YELLOW)
    mode: RunMode = (
        "fast" if fast else "mock" if mock or loaded.suite.run.mode == "mock" else "batch"
    )
    options = RunOptions(
        mode=mode,
        no_cache=no_cache,
        limit=limit,
        tags=tag or [],
        label=label,
        store_dir=store_dir,
        progress=lambda msg: typer.secho(msg, fg=typer.colors.CYAN, err=True),
    )
    try:
        record = asyncio.run(execute(loaded, checked.items, options))
    except ConfigError as exc:
        _echo_error(str(exc))
        raise typer.Exit(EXIT_CONFIG) from exc
    store = FileRunStore(store_dir)
    baseline = store.baseline(record.suite)
    gates = [GateResult.model_validate(g) for g in record.gates]
    path = store.save(record)
    print_summary(record)
    print_gates(gates)
    typer.echo(f"saved: {path}")
    if report_path is not None:
        comparison = compare_runs(baseline, record) if baseline else None
        typer.echo(f"report: {write_report(record, report_path, None, comparison)}")
    if record.status == "interrupted" or any(not g.ok and not g.skipped for g in gates):
        raise typer.Exit(EXIT_GATES)


@app.command()
def compare(
    run_a: Annotated[str | None, typer.Argument(help="Reference run (default: baseline).")] = None,
    run_b: Annotated[str | None, typer.Argument(help="New run (default: latest).")] = None,
    suite: Annotated[
        str | None, typer.Option("--suite", help="Suite name for latest/baseline.")
    ] = None,
    store_dir: Annotated[Path, typer.Option("--store-dir")] = Path(".tcevals"),
    report_path: Annotated[
        Path | None, typer.Option("--report", help="Also write a report (.html or .md).")
    ] = None,
) -> None:
    """Compare two runs: metric deltas, broken and fixed examples, gates."""
    store = FileRunStore(store_dir)
    try:
        if run_a is not None and run_b is None:
            run_a, run_b = None, run_a
        new = store.load(run_b or "latest", suite)
        reference = store.load(run_a or "baseline", suite or new.suite)
    except RunNotFound as exc:
        _echo_error(str(exc))
        raise typer.Exit(EXIT_CONFIG) from exc
    comparison = compare_runs(reference, new)
    print_comparison(comparison)
    if report_path is not None:
        typer.echo(f"report: {write_report(new, report_path, None, comparison)}")
    if comparison.gates_failed:
        raise typer.Exit(EXIT_GATES)


@baseline_app.command("set")
def baseline_set(
    run_ref: Annotated[str, typer.Argument(metavar="RUN", help="Run id, file or `latest`.")],
    suite: Annotated[str | None, typer.Option("--suite")] = None,
    store_dir: Annotated[Path, typer.Option("--store-dir")] = Path(".tcevals"),
) -> None:
    """Pin a run as the baseline of its suite."""
    store = FileRunStore(store_dir)
    try:
        record = store.load(run_ref, suite)
    except RunNotFound as exc:
        _echo_error(str(exc))
        raise typer.Exit(EXIT_CONFIG) from exc
    store.set_baseline(record)
    typer.echo(f"baseline of `{record.suite}` is now {record.id}")


@app.command()
def report(
    run_ref: Annotated[str, typer.Argument(metavar="RUN", help="Run id, file or `latest`.")],
    fmt: Annotated[
        str | None, typer.Option("--format", help="html or md (default: by -o suffix, else html).")
    ] = None,
    output: Annotated[Path | None, typer.Option("-o", "--output", help="Output file.")] = None,
    against: Annotated[
        str | None, typer.Option("--compare", help="Compare with this run (e.g. baseline).")
    ] = None,
    suite: Annotated[str | None, typer.Option("--suite")] = None,
    store_dir: Annotated[Path, typer.Option("--store-dir")] = Path(".tcevals"),
) -> None:
    """Build a self-contained HTML report or a Markdown summary of a run."""
    if fmt not in (None, "html", "md"):
        _echo_error("--format must be html or md")
        raise typer.Exit(EXIT_CONFIG)
    store = FileRunStore(store_dir)
    try:
        record = store.load(run_ref, suite)
        comparison = (
            compare_runs(store.load(against, suite or record.suite), record) if against else None
        )
    except RunNotFound as exc:
        _echo_error(str(exc))
        raise typer.Exit(EXIT_CONFIG) from exc
    kind = cast("Format | None", fmt)
    if output is None:
        text = (
            render_markdown(record, comparison) if kind == "md" else render_html(record, comparison)
        )
        typer.echo(text, nl=False)
        return
    path = write_report(record, output, kind, comparison)
    typer.echo(f"report: {path}")


@batches_app.callback()
def batches_list(
    ctx: typer.Context,
    suite: Annotated[str | None, typer.Option("--suite", help="Only this suite.")] = None,
    store_dir: Annotated[Path, typer.Option("--store-dir")] = Path(".tcevals"),
) -> None:
    """List batches that were sent but not collected yet."""
    ctx.obj = store_dir
    if ctx.invoked_subcommand is not None:
        return
    pending = describe_states(store_dir, suite)
    if not pending:
        typer.echo("no pending batches")
        return
    for entry in pending:
        typer.echo(
            f"{entry['batch_id']}  suite={entry['suite']}  requests={entry['requests']}  "
            f"sent={entry['created_at']}"
        )
    typer.echo("collect them by running the same `tcevals run` again")


@batches_app.command("cancel")
def batches_cancel(ctx: typer.Context, batch_id: Annotated[str, typer.Argument()]) -> None:
    """Cancel a pending batch at Anthropic and forget it locally."""
    store_dir: Path = ctx.obj or Path(".tcevals")
    try:
        found = asyncio.run(_cancel(store_dir, batch_id))
    except ClaudeUnavailable as exc:
        _echo_error(str(exc))
        raise typer.Exit(EXIT_CONFIG) from exc
    typer.echo(f"canceled {batch_id}" + ("" if found else " (it was not in the local list)"))


async def _cancel(store_dir: Path, batch_id: str) -> bool:
    client = make_client(http_client_factory=_HTTP_CLIENT_FACTORY)
    try:
        return await cancel_batch(client, store_dir, batch_id)
    finally:
        await client.close()


_HTTP_CLIENT_FACTORY: HttpClientFactory | None = None  # tests only


def main() -> None:
    """Entry point: load `.env` from the working folder, then run the CLI."""
    load_dotenv(Path.cwd() / ".env", override=False)
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
