"""Pydantic models for ``suite.yaml`` and helpers to load it (SPEC §4)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

Effort = Literal["low", "medium", "high", "xhigh", "max"]

SAMPLING_PARAMS = ("temperature", "top_p", "top_k")
SAMPLING_HINT = (
    "is not supported for Anthropic models: current Claude models and API version reject "
    "sampling parameters with HTTP 400. Remove it; use `effort` to control reasoning depth."
)


class ConfigError(Exception):
    """Invalid suite configuration (CLI exit code 2)."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _reject_sampling(data: Any, where: str) -> Any:
    if isinstance(data, dict):
        for key in SAMPLING_PARAMS:
            if key in data:
                raise ValueError(f"{where}: `{key}` {SAMPLING_HINT}")
    return data


class ModelBy(_Strict):
    """Pick the model of a chain step from the answer of an earlier step."""

    from_: str = Field(alias="from")
    map: dict[str, str]
    default: str | None = None

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class AnthropicParams(_Strict):
    """Parameters shared by every request sent to Claude."""

    model: str = "claude-haiku-5-5"
    system: str | None = None
    system_file: str | None = None
    prompt_template: str = "{{ input }}"
    max_tokens: int = Field(default=1024, ge=1)
    effort: Effort | None = None
    thinking: dict[str, Any] | None = None

    @model_validator(mode="before")
    @classmethod
    def _no_sampling(cls, data: Any) -> Any:
        return _reject_sampling(data, "target")


class AnthropicTarget(AnthropicParams):
    type: Literal["anthropic"]
    timeout_s: float = Field(default=60, gt=0)


class ChainStep(AnthropicParams):
    enabled: bool = True
    model_by: ModelBy | None = None

    @model_validator(mode="before")
    @classmethod
    def _no_sampling_step(cls, data: Any) -> Any:
        return _reject_sampling(data, "chain step")


class ChainTarget(_Strict):
    type: Literal["chain"]
    steps: dict[str, ChainStep]
    timeout_s: float = Field(default=60, gt=0)

    @model_validator(mode="after")
    def _check_steps(self) -> ChainTarget:
        if not self.steps:
            raise ValueError("chain target needs at least one step")
        if not any(step.enabled for step in self.steps.values()):
            raise ValueError("chain target: all steps are disabled")
        names = list(self.steps)
        for index, (name, step) in enumerate(self.steps.items()):
            if step.model_by is not None:
                source = step.model_by.from_
                if source not in names[:index]:
                    raise ValueError(
                        f"chain step `{name}`: model_by.from `{source}` must name an earlier step"
                    )
        return self


class OpenAICompatTarget(_Strict):
    type: Literal["openai_compat"]
    base_url: str
    model: str
    api_key_env: str = "OPENAI_API_KEY"
    system: str | None = None
    system_file: str | None = None
    prompt_template: str = "{{ input }}"
    max_tokens: int = Field(default=1024, ge=1)
    temperature: float | None = None
    timeout_s: float = Field(default=60, gt=0)


class HttpTarget(_Strict):
    type: Literal["http"]
    url: str
    method: Literal["POST", "PUT"] = "POST"
    headers: dict[str, str] = Field(default_factory=dict)
    body_template: Any = Field(default_factory=lambda: {"input": "{{ input }}"})
    response_path: str = "$"
    timeout_s: float = Field(default=60, gt=0)


class PythonTarget(_Strict):
    type: Literal["python"]
    function: str
    timeout_s: float = Field(default=60, gt=0)

    @field_validator("function")
    @classmethod
    def _check_function(cls, value: str) -> str:
        if not re.fullmatch(r"[\w.]+:[\w]+", value):
            raise ValueError("python target: `function` must look like `package.module:function`")
        return value


class CommandTarget(_Strict):
    type: Literal["command"]
    command: list[str] = Field(min_length=1)
    mode: Literal["request", "answer"] = "request"
    cwd: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    timeout_s: float = Field(default=60, gt=0)


class MockTarget(_Strict):
    type: Literal["mock"]
    timeout_s: float = Field(default=60, gt=0)


TargetConfig = Annotated[
    AnthropicTarget
    | ChainTarget
    | OpenAICompatTarget
    | HttpTarget
    | PythonTarget
    | CommandTarget
    | MockTarget,
    Field(discriminator="type"),
]

CLAUDE_TARGETS = ("anthropic", "chain")


# --- scorers -----------------------------------------------------------------


class _ScorerBase(_Strict):
    name: str | None = None
    step: str | None = None


class ExactScorer(_ScorerBase):
    type: Literal["exact"]
    case_sensitive: bool = False
    strip: bool = True


class ContainsScorer(_ScorerBase):
    type: Literal["contains"]
    values: list[str] | None = None
    mode: Literal["all", "any"] = "all"
    case_sensitive: bool = False


class RegexScorer(_ScorerBase):
    type: Literal["regex"]
    pattern: str
    flags: list[Literal["IGNORECASE", "MULTILINE", "DOTALL"]] = Field(default_factory=list)

    @field_validator("pattern")
    @classmethod
    def _compile(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as exc:
            raise ValueError(f"regex scorer: invalid pattern: {exc}") from exc
        return value


class JsonSchemaScorer(_ScorerBase):
    type: Literal["json_schema"]
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    schema_file: str | None = None

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    @model_validator(mode="after")
    def _one_schema(self) -> JsonSchemaScorer:
        if (self.schema_ is None) == (self.schema_file is None):
            raise ValueError("json_schema scorer: set exactly one of `schema` or `schema_file`")
        return self


class NumericScorer(_ScorerBase):
    type: Literal["numeric"]
    abs_tol: float | None = Field(default=None, ge=0)
    rel_tol: float | None = Field(default=None, ge=0)


class CriticalSpec(_Strict):
    expected: str
    predicted: str


class ClassificationScorer(_ScorerBase):
    type: Literal["classification"]
    labels: list[str] = Field(min_length=2)
    normalize: bool = True
    aliases: dict[str, str] = Field(default_factory=dict)
    critical: CriticalSpec | None = None
    critical_weight: float = Field(default=1.0, ge=0)

    @model_validator(mode="after")
    def _check_labels(self) -> ClassificationScorer:
        known = set(self.labels)
        bad = [v for v in self.aliases.values() if v not in known]
        if bad:
            raise ValueError(f"classification scorer: aliases point to unknown labels {bad}")
        if self.critical and not {self.critical.expected, self.critical.predicted} <= known:
            raise ValueError("classification scorer: `critical` uses labels not in `labels`")
        return self


class JudgeParams(_Strict):
    provider: Literal["anthropic", "openai_compat", "mock"] = "anthropic"
    model: str = "claude-sonnet-5-5"
    effort: Effort | None = "low"
    max_tokens: int = Field(default=1024, ge=1)
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"

    @model_validator(mode="before")
    @classmethod
    def _no_sampling(cls, data: Any) -> Any:
        return _reject_sampling(data, "judge")


class JudgeScorer(_ScorerBase, JudgeParams):
    type: Literal["judge"]
    criteria: str
    use_expected: bool = True  # false when `expected` is not a reference answer (e.g. a label)


class GroundedScorer(_ScorerBase, JudgeParams):
    type: Literal["grounded"]


class RankingScorer(_ScorerBase):
    type: Literal["ranking"]
    k: int = Field(default=5, ge=1)


class CommandScorer(_ScorerBase):
    type: Literal["command"]
    command: list[str] = Field(min_length=1)
    cwd: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    timeout_s: float = Field(default=60, gt=0)


class PiiScorer(_ScorerBase):
    type: Literal["pii_check"]


ScorerConfig = Annotated[
    ExactScorer
    | ContainsScorer
    | RegexScorer
    | JsonSchemaScorer
    | NumericScorer
    | ClassificationScorer
    | JudgeScorer
    | GroundedScorer
    | RankingScorer
    | CommandScorer
    | PiiScorer,
    Field(discriminator="type"),
]


# --- run, gates, pricing -------------------------------------------------------


class RunConfig(_Strict):
    mode: Literal["batch", "mock"] = "batch"
    batch_chunk_size: int = Field(default=200, ge=1, le=100_000)
    poll_interval_s: float = Field(default=30, gt=0)
    max_wait_h: float = Field(default=24, gt=0)
    concurrency: int = Field(default=8, ge=1)
    repeats: int = Field(default=1, ge=1)
    cache: bool = True
    max_cost_usd: float | None = Field(default=None, gt=0)

    @model_validator(mode="before")
    @classmethod
    def _no_fast(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if data.get("mode") == "fast":
                raise ValueError(
                    "run.mode: the fast run (regular API calls, full price) cannot be enabled "
                    "in the config. Use the `--fast` flag of `tcevals run` for a single run."
                )
            if "fast" in data:
                raise ValueError("run.fast: use the `--fast` flag of `tcevals run` instead")
        return data


class Gate(_Strict):
    min: float | None = None
    max: float | None = None
    max_drop: float | None = Field(default=None, ge=0)
    metric: str | None = None

    @model_validator(mode="after")
    def _any_bound(self) -> Gate:
        if self.min is None and self.max is None and self.max_drop is None:
            raise ValueError("gate needs `min`, `max` or `max_drop`")
        return self


class PriceTier(_Strict):
    above_input_tokens: int = Field(ge=0)
    input: float = Field(ge=0)
    output: float = Field(ge=0)


class ModelPrice(_Strict):
    input: float | None = Field(default=None, ge=0)
    output: float | None = Field(default=None, ge=0)
    cache_read: float | None = Field(default=None, ge=0)
    tiers: list[PriceTier] = Field(default_factory=list)


GATE_METRICS = {
    "accuracy",
    "critical_rate",
    "error_rate",
    "refusal_rate",
    "cost_total_usd",
    "cost_per_item_usd",
    "latency_p50_ms",
    "latency_p95_ms",
}


class Suite(_Strict):
    name: str
    description: str = ""
    dataset: str
    target: TargetConfig
    scorers: list[ScorerConfig] = Field(min_length=1)
    run: RunConfig = Field(default_factory=RunConfig)
    gates: dict[str, Gate] = Field(default_factory=dict)
    pricing: dict[str, ModelPrice] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> Suite:
        names: list[str] = []
        for scorer in self.scorers:
            name = scorer.name or scorer.type
            if name in names:
                raise ValueError(f"scorers: duplicate name `{name}` (set `name` to separate them)")
            names.append(name)
            if scorer.step is not None:
                if not isinstance(self.target, ChainTarget):
                    raise ValueError(f"scorer `{name}`: `step` is only valid for a chain target")
                if scorer.step not in self.target.steps:
                    raise ValueError(f"scorer `{name}`: unknown chain step `{scorer.step}`")
        for key, gate in self.gates.items():
            if key == "regression":
                if gate.max_drop is None:
                    raise ValueError("gates.regression needs `max_drop`")
                metric = gate.metric or "accuracy"
                if not _is_metric(metric, names):
                    raise ValueError(f"gates.regression: unknown metric `{metric}`")
                continue
            if not _is_metric(key, names):
                raise ValueError(f"gates: unknown metric `{key}`")
            if gate.min is None and gate.max is None:
                raise ValueError(f"gates.{key}: needs `min` or `max`")
        if "critical_rate" in self.gates and not any(
            isinstance(s, ClassificationScorer) and s.critical for s in self.scorers
        ):
            raise ValueError(
                "gates.critical_rate needs a classification scorer with `critical` set"
            )
        return self

    @property
    def scorer_names(self) -> list[str]:
        return [s.name or s.type for s in self.scorers]

    def scorer_active(self, scorer: ScorerConfig) -> bool:
        """A scorer of a chain step is off when that step is disabled in this run."""
        if scorer.step is None or not isinstance(self.target, ChainTarget):
            return True
        return self.target.steps[scorer.step].enabled

    @property
    def active_scorers(self) -> list[ScorerConfig]:
        return [s for s in self.scorers if self.scorer_active(s)]

    @property
    def inactive_scorer_names(self) -> list[str]:
        return [s.name or s.type for s in self.scorers if not self.scorer_active(s)]


def _is_metric(key: str, scorer_names: list[str]) -> bool:
    if key in GATE_METRICS:
        return True
    match = re.fullmatch(r"scorers\.([^.]+)\.pass_rate", key)
    return bool(match and match.group(1) in scorer_names)


class LoadedSuite(BaseModel):
    """A validated suite together with the folder it was loaded from."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    suite: Suite
    path: Path
    raw: dict[str, Any]

    @property
    def base_dir(self) -> Path:
        return self.path.parent

    def resolve(self, relative: str) -> Path:
        candidate = Path(relative)
        return candidate if candidate.is_absolute() else (self.base_dir / candidate).resolve()


# --- --set overrides -------------------------------------------------------------


def parse_override(text: str) -> tuple[list[str], Any]:
    """Parse ``key.path=value``; the value is read as YAML (numbers, null, lists...)."""
    if "=" not in text:
        raise ConfigError(f"--set {text!r}: expected key=value")
    key, raw_value = text.split("=", 1)
    parts = [p for p in key.strip().split(".") if p]
    if not parts:
        raise ConfigError(f"--set {text!r}: empty key")
    stripped = raw_value.strip()
    if not stripped:
        return parts, ""
    try:
        value = yaml.safe_load(raw_value)
    except yaml.YAMLError as exc:
        if stripped.startswith(("[", "{")):
            raise ConfigError(f"--set {text!r}: cannot parse value: {exc}") from exc
        return parts, raw_value  # plain text such as a prompt template
    if isinstance(value, dict) and not stripped.startswith("{"):
        return parts, raw_value  # "answer: {{ input }}" is text, not a mapping
    return parts, value


def apply_overrides(raw: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    for text in overrides:
        parts, value = parse_override(text)
        node: dict[str, Any] = raw
        for part in parts[:-1]:
            child = node.get(part)
            if child is None:
                child = {}
                node[part] = child
            elif not isinstance(child, dict):
                raise ConfigError(f"--set {text!r}: `{part}` is not a mapping")
            node = child
        node[parts[-1]] = value
    return raw


def _format_validation_error(exc: ValidationError, path: Path) -> str:
    lines = [f"{path}: invalid suite configuration"]
    for err in exc.errors():
        location = ".".join(str(p) for p in err["loc"])
        message = err["msg"].removeprefix("Value error, ")
        lines.append(f"  - {location or '(root)'}: {message}")
    return "\n".join(lines)


def load_suite(path: str | Path, overrides: list[str] | None = None) -> LoadedSuite:
    """Read, override and validate a suite file. Raises :class:`ConfigError`."""
    suite_path = Path(path)
    if suite_path.is_dir():
        suite_path = suite_path / "suite.yaml"
    if not suite_path.is_file():
        raise ConfigError(f"suite file not found: {suite_path}")
    try:
        raw = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{suite_path}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{suite_path}: the suite must be a YAML mapping")
    raw = apply_overrides(raw, overrides or [])
    try:
        suite = Suite.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(exc, suite_path)) from exc
    return LoadedSuite(suite=suite, path=suite_path.resolve(), raw=raw)
