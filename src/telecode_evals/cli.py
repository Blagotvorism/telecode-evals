"""Command line interface ``tcevals`` (SPEC §10)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv

from telecode_evals import __version__
from telecode_evals.checks import check_suite
from telecode_evals.config import ConfigError, load_suite
from telecode_evals.dataset import DatasetError
from telecode_evals.scaffold import create_suite, ensure_gitignore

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
) -> None:
    """Run the suite."""
    _not_ready("run")


@app.command()
def compare(
    run_a: Annotated[str | None, typer.Argument()] = None,
    run_b: Annotated[str | None, typer.Argument()] = None,
) -> None:
    """Compare two runs (baseline vs latest by default)."""
    _not_ready("compare")


@baseline_app.command("set")
def baseline_set(run_ref: Annotated[str, typer.Argument(metavar="RUN")]) -> None:
    """Pin a run as the baseline."""
    _not_ready("baseline set")


@app.command()
def report(run_ref: Annotated[str, typer.Argument(metavar="RUN")]) -> None:
    """Build an HTML or Markdown report."""
    _not_ready("report")


@batches_app.callback()
def batches_list(ctx: typer.Context) -> None:
    """List pending batches."""
    if ctx.invoked_subcommand is None:
        _not_ready("batches")


@batches_app.command("cancel")
def batches_cancel(batch_id: Annotated[str, typer.Argument()]) -> None:
    """Cancel a pending batch."""
    _not_ready("batches cancel")


def main() -> None:
    """Entry point: load `.env` from the working folder, then run the CLI."""
    load_dotenv(Path.cwd() / ".env", override=False)
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
