"""Comparing runs and checking gates (SPEC §4, §8)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from telecode_evals.config import Gate, Suite
from telecode_evals.metrics import metric_value
from telecode_evals.records import RunRecord

LOWER_IS_BETTER = {
    "critical_rate",
    "error_rate",
    "refusal_rate",
    "cost_total_usd",
    "cost_per_item_usd",
    "latency_p50_ms",
    "latency_p95_ms",
}

BASE_METRICS = [
    "accuracy",
    "critical_rate",
    "error_rate",
    "refusal_rate",
    "cost_total_usd",
    "cost_per_item_usd",
    "latency_p50_ms",
    "latency_p95_ms",
]


class GateResult(BaseModel):
    name: str
    metric: str
    value: float | None = None
    bound: str = ""
    ok: bool = True
    skipped: bool = False
    message: str = ""


class MetricDelta(BaseModel):
    metric: str
    a: float | None
    b: float | None
    delta: float | None
    better: bool | None  # None: no change or not comparable


class Comparison(BaseModel):
    run_a: str
    run_b: str
    label_a: str | None = None
    label_b: str | None = None
    deltas: list[MetricDelta] = Field(default_factory=list)
    broke: list[str] = Field(default_factory=list)
    fixed: list[str] = Field(default_factory=list)
    still_failing: list[str] = Field(default_factory=list)
    only_in_a: list[str] = Field(default_factory=list)
    only_in_b: list[str] = Field(default_factory=list)
    gates: list[GateResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @property
    def gates_failed(self) -> list[GateResult]:
        return [g for g in self.gates if not g.ok and not g.skipped]


def metric_keys(*records: RunRecord) -> list[str]:
    keys = list(BASE_METRICS)
    for record in records:
        for name in record.metrics.get("scorers", {}):
            key = f"scorers.{name}.pass_rate"
            if key not in keys:
                keys.append(key)
    return keys


def item_outcomes(record: RunRecord) -> dict[str, bool]:
    """Did an example pass the main scorer? With repeats: only if every repeat passed."""
    primary = record.metrics.get("primary_scorer")
    passes: dict[str, list[bool]] = defaultdict(list)
    for unit in record.results:
        score = unit.scores.get(primary) if primary else None
        passes[unit.item_id].append(bool(score and score.passed))
    return {item: all(values) for item, values in passes.items()}


def suite_of(record: RunRecord) -> Suite | None:
    try:
        return Suite.model_validate(record.config)
    except ValidationError:
        return None


def check_gates(
    gates: dict[str, Gate], metrics: dict[str, Any], baseline: dict[str, Any] | None
) -> list[GateResult]:
    results: list[GateResult] = []
    inactive = set(metrics.get("inactive_scorers") or [])
    for name, gate in gates.items():
        scorer = name.split(".")[1] if name.startswith("scorers.") else None
        if scorer in inactive:
            results.append(
                GateResult(
                    name=name,
                    metric=name,
                    skipped=True,
                    message=f"scorer `{scorer}` is off in this run (its chain step is disabled)",
                )
            )
            continue
        if name == "regression":
            metric = gate.metric or "accuracy"
            value = metric_value(metrics, metric)
            if baseline is None:
                results.append(
                    GateResult(
                        name=name,
                        metric=metric,
                        value=value,
                        skipped=True,
                        message="no baseline — regression gate skipped "
                        "(set one with `tcevals baseline set <run>`)",
                    )
                )
                continue
            base = metric_value(baseline, metric)
            assert gate.max_drop is not None
            if value is None or base is None:
                results.append(
                    GateResult(
                        name=name,
                        metric=metric,
                        value=value,
                        ok=False,
                        message=f"{metric} is unknown in one of the runs",
                    )
                )
                continue
            drop = base - value if metric not in LOWER_IS_BETTER else value - base
            ok = drop <= gate.max_drop + 1e-12
            results.append(
                GateResult(
                    name=name,
                    metric=metric,
                    value=value,
                    bound=f"max_drop {gate.max_drop:g} vs baseline {base:.4g}",
                    ok=ok,
                    message=""
                    if ok
                    else f"{metric} dropped by {drop:.4g} "
                    f"(baseline {base:.4g} → {value:.4g}, allowed {gate.max_drop:g})",
                )
            )
            continue
        value = metric_value(metrics, name)
        bounds = []
        problems = []
        if value is None:
            results.append(
                GateResult(name=name, metric=name, ok=False, message=f"{name} is unknown")
            )
            continue
        if gate.min is not None:
            bounds.append(f"min {gate.min:g}")
            if value < gate.min - 1e-12:
                problems.append(f"{name} = {value:.4g} is below {gate.min:g}")
        if gate.max is not None:
            bounds.append(f"max {gate.max:g}")
            if value > gate.max + 1e-12:
                problems.append(f"{name} = {value:.4g} is above {gate.max:g}")
        results.append(
            GateResult(
                name=name,
                metric=name,
                value=value,
                bound=", ".join(bounds),
                ok=not problems,
                message="; ".join(problems),
            )
        )
    return results


def compare_runs(a: RunRecord, b: RunRecord, gates: dict[str, Gate] | None = None) -> Comparison:
    """``a`` is the reference (baseline), ``b`` the new run."""
    comparison = Comparison(run_a=a.id, run_b=b.id, label_a=a.label, label_b=b.label)
    if a.suite != b.suite:
        comparison.warnings.append(f"different suites: {a.suite} vs {b.suite}")
    if a.mode != b.mode:
        comparison.warnings.append(
            f"different modes ({a.mode} vs {b.mode}): latencies are not comparable"
        )
    for key in metric_keys(a, b):
        va, vb = metric_value(a.metrics, key), metric_value(b.metrics, key)
        delta = vb - va if va is not None and vb is not None else None
        better = None
        if delta is not None and abs(delta) > 1e-12:
            better = delta < 0 if key in LOWER_IS_BETTER else delta > 0
        comparison.deltas.append(MetricDelta(metric=key, a=va, b=vb, delta=delta, better=better))
    out_a, out_b = item_outcomes(a), item_outcomes(b)
    for item in sorted(set(out_a) | set(out_b)):
        if item not in out_b:
            comparison.only_in_a.append(item)
        elif item not in out_a:
            comparison.only_in_b.append(item)
        elif out_a[item] and not out_b[item]:
            comparison.broke.append(item)
        elif not out_a[item] and out_b[item]:
            comparison.fixed.append(item)
        elif not out_a[item] and not out_b[item]:
            comparison.still_failing.append(item)
    if gates is None:
        suite = suite_of(b)
        gates = suite.gates if suite else {}
    comparison.gates = check_gates(gates, b.metrics, a.metrics)
    return comparison
