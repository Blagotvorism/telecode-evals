"""Run metrics (SPEC §7): accuracy, per scorer, per class, per tag, cost, latency, stability."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from telecode_evals.config import ClassificationScorer, RankingScorer, Suite
from telecode_evals.records import RunRecord, UnitResult


def percentile(values: list[float], q: float) -> float | None:
    """Linear interpolation percentile (q in 0..100)."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q / 100
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _rate(units: list[UnitResult], name: str) -> float | None:
    if not units:
        return None
    return sum(1 for u in units if u.scores.get(name) and u.scores[name].passed) / len(units)


def _classification(
    units: list[UnitResult], name: str, config: ClassificationScorer
) -> dict[str, Any]:
    labels = list(config.labels)
    other = "(other)"
    matrix: dict[str, dict[str, int]] = {e: {p: 0 for p in [*labels, other]} for e in labels}
    critical = 0
    errors = 0
    for unit in units:
        score = unit.scores.get(name)
        if score is None or score.error:
            errors += 1
            continue
        expected = score.details.get("expected")
        predicted = score.details.get("predicted")
        if expected not in matrix:
            continue
        matrix[expected][predicted if predicted in labels else other] += 1
        if score.details.get("critical"):
            critical += 1
    per_class: dict[str, dict[str, float | int | None]] = {}
    f1s: list[float] = []
    for label in labels:
        tp = matrix[label][label]
        fp = sum(matrix[e][label] for e in labels if e != label)
        fn = sum(v for p, v in matrix[label].items() if p != label)
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall
            else (0.0 if precision is not None and recall is not None else None)
        )
        if f1 is not None:
            f1s.append(f1)
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
    total = len(units)
    wrong = total - sum(matrix[label][label] for label in labels) - errors
    weighted = (
        (wrong - critical + critical * config.critical_weight + errors) / total if total else None
    )
    return {
        "labels": labels,
        "confusion_matrix": matrix,
        "per_class": per_class,
        "macro_f1": sum(f1s) / len(f1s) if f1s else None,
        "critical_errors": critical,
        "critical_rate": critical / total if total else None,
        "weighted_error_rate": weighted,
        "critical": config.critical.model_dump() if config.critical else None,
        "critical_weight": config.critical_weight,
    }


def _ranking(units: list[UnitResult], name: str) -> dict[str, float | None]:
    values: dict[str, list[float]] = defaultdict(list)
    for unit in units:
        score = unit.scores.get(name)
        if score is None or score.error:
            continue
        for key in ("hit_at_k", "precision_at_k", "mrr"):
            values[key].append(float(score.details.get(key, 0.0)))
    return {key: (sum(v) / len(v) if v else None) for key, v in values.items()}


def compute(record: RunRecord, suite: Suite) -> dict[str, Any]:
    units = record.results
    active = suite.active_scorers
    names = [s.name or s.type for s in active]
    primary = names[0] if names else ""
    total = len(units)
    statuses: defaultdict[str, int] = defaultdict(int)
    for unit in units:
        statuses[unit.response.status] += 1
    latencies = [u.response.latency_ms for u in units if u.response.latency_ms is not None]
    costs = [u.cost_usd for u in units]
    known = [c for c in costs if c is not None]
    cost_total = sum(known) if known else None
    metrics: dict[str, Any] = {
        "items": len({u.item_id for u in units}),
        "units": total,
        "primary_scorer": primary,
        "inactive_scorers": suite.inactive_scorer_names,
        "accuracy": _rate(units, primary),
        "error_rate": (statuses["error"] + statuses["skipped"]) / total if total else None,
        "refusal_rate": statuses["refusal"] / total if total else None,
        "statuses": dict(statuses),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "latency_measured": len(latencies),
        "batch_wait_s": record.batch_wait_s,
        "cost_total_usd": cost_total,
        "cost_per_item_usd": cost_total / total if cost_total is not None and total else None,
        "cost_unknown_units": sum(1 for c in costs if c is None),
        "spent_usd": record.spent_usd,
        "judge_spent_usd": record.judge_spent_usd,
        "input_tokens": sum(x.input_tokens for u in units for x in u.response.usage),
        "output_tokens": sum(x.output_tokens for u in units for x in u.response.usage),
        "cached_units": sum(1 for u in units if u.response.cached),
        "scorers": {},
        "tags": {},
    }
    for config, name in zip(active, names, strict=True):
        scored = [u.scores.get(name) for u in units]
        entry: dict[str, Any] = {
            "type": config.type,
            "pass_rate": _rate(units, name),
            "mean_score": (
                sum(s.value for s in scored if s is not None) / total if total else None
            ),
            "errors": sum(1 for s in scored if s is not None and s.error),
        }
        if isinstance(config, ClassificationScorer):
            entry["classification"] = _classification(units, name, config)
        if isinstance(config, RankingScorer):
            entry["ranking"] = _ranking(units, name)
        metrics["scorers"][name] = entry
    critical = [
        metrics["scorers"][n]["classification"]
        for c, n in zip(active, names, strict=True)
        if isinstance(c, ClassificationScorer) and c.critical
    ]
    metrics["critical_rate"] = critical[0]["critical_rate"] if critical else None
    tags: dict[str, list[UnitResult]] = defaultdict(list)
    for unit in units:
        for tag in unit.tags:
            tags[tag].append(unit)
    metrics["tags"] = {
        tag: {"units": len(group), "accuracy": _rate(group, primary)}
        for tag, group in sorted(tags.items())
    }
    if suite.run.repeats > 1:
        metrics["stability"] = _stability(units, primary)
    return metrics


def _stability(units: list[UnitResult], primary: str) -> dict[str, Any]:
    by_item: dict[str, list[bool]] = defaultdict(list)
    for unit in units:
        score = unit.scores.get(primary)
        by_item[unit.item_id].append(bool(score and score.passed))
    per_item = {item: sum(v) / len(v) for item, v in by_item.items()}
    stable = sum(1 for v in by_item.values() if all(v) or not any(v))
    return {
        "per_item_pass_share": per_item,
        "stable_items": stable,
        "stable_share": stable / len(by_item) if by_item else None,
    }


def metric_value(metrics: dict[str, Any], key: str) -> float | None:
    """Look up a gate metric: ``accuracy`` or ``scorers.<name>.pass_rate``."""
    if key.startswith("scorers."):
        _, name, field = key.split(".", 2)
        value = metrics.get("scorers", {}).get(name, {}).get(field)
    else:
        value = metrics.get(key)
    return float(value) if isinstance(value, int | float) else None
