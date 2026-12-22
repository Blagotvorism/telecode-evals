"""Static checks of a suite: referenced files exist, dataset is valid, PII warnings."""

from __future__ import annotations

from dataclasses import dataclass, field

from telecode_evals.config import (
    AnthropicTarget,
    ChainTarget,
    CommandScorer,
    CommandTarget,
    ConfigError,
    JsonSchemaScorer,
    LoadedSuite,
    OpenAICompatTarget,
)
from telecode_evals.dataset import Item, load_dataset, pii_warnings


@dataclass
class CheckResult:
    items: list[Item]
    warnings: list[str] = field(default_factory=list)


def _require_file(loaded: LoadedSuite, relative: str, what: str) -> None:
    if not loaded.resolve(relative).is_file():
        raise ConfigError(f"{what} not found: {relative} (paths are relative to suite.yaml)")


def _require_dir(loaded: LoadedSuite, relative: str, what: str) -> None:
    if not loaded.resolve(relative).is_dir():
        raise ConfigError(f"{what} not found: {relative} (paths are relative to suite.yaml)")


def check_suite(loaded: LoadedSuite) -> CheckResult:
    """Validate files referenced by the suite and load its dataset."""
    suite = loaded.suite
    target = suite.target
    if isinstance(target, AnthropicTarget | OpenAICompatTarget) and target.system_file:
        _require_file(loaded, target.system_file, "target.system_file")
    if isinstance(target, ChainTarget):
        for name, step in target.steps.items():
            if step.system_file:
                _require_file(loaded, step.system_file, f"target.steps.{name}.system_file")
    if isinstance(target, CommandTarget) and target.cwd:
        _require_dir(loaded, target.cwd, "target.cwd")
    for scorer in suite.scorers:
        if isinstance(scorer, JsonSchemaScorer) and scorer.schema_file:
            label = scorer.name or scorer.type
            _require_file(loaded, scorer.schema_file, f"scorer `{label}` schema_file")
        if isinstance(scorer, CommandScorer) and scorer.cwd:
            _require_dir(loaded, scorer.cwd, f"scorer `{scorer.name or scorer.type}` cwd")
    items = load_dataset(loaded.resolve(suite.dataset))
    return CheckResult(items=items, warnings=pii_warnings(items))
