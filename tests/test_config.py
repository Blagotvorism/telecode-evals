from __future__ import annotations

from pathlib import Path

import pytest

from conftest import basic_suite, write_suite
from telecode_evals.config import (
    ChainTarget,
    ConfigError,
    apply_overrides,
    load_suite,
    parse_override,
)


def test_load_minimal(tmp_path: Path) -> None:
    loaded = load_suite(write_suite(tmp_path / "s", basic_suite()))
    assert loaded.suite.name == "demo"
    assert loaded.suite.run.mode == "batch"
    assert loaded.suite.scorer_names == ["classification"]
    assert loaded.resolve("data.jsonl") == (tmp_path / "s" / "data.jsonl").resolve()


def test_load_folder_path(tmp_path: Path) -> None:
    write_suite(tmp_path / "s", basic_suite())
    assert load_suite(tmp_path / "s").suite.name == "demo"


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_suite(tmp_path / "nope.yaml")


def test_invalid_yaml(tmp_path: Path) -> None:
    path = tmp_path / "suite.yaml"
    path.write_text("name: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_suite(path)


def test_not_mapping(tmp_path: Path) -> None:
    path = tmp_path / "suite.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_suite(path)


@pytest.mark.parametrize("param", ["temperature", "top_p", "top_k"])
def test_sampling_params_rejected(tmp_path: Path, param: str) -> None:
    suite = basic_suite(target={"type": "anthropic", param: 0})
    with pytest.raises(ConfigError, match=f"`{param}`.*effort"):
        load_suite(write_suite(tmp_path / "s", suite))


def test_sampling_rejected_in_judge_and_step(tmp_path: Path) -> None:
    suite = basic_suite(
        scorers=[{"type": "judge", "criteria": "ok", "temperature": 0}],
    )
    with pytest.raises(ConfigError, match="judge"):
        load_suite(write_suite(tmp_path / "a", suite))
    chain = basic_suite(target={"type": "chain", "steps": {"one": {"temperature": 0.2}}})
    with pytest.raises(ConfigError, match="temperature"):
        load_suite(write_suite(tmp_path / "b", chain))


def test_openai_compat_allows_temperature(tmp_path: Path) -> None:
    suite = basic_suite(
        target={"type": "openai_compat", "base_url": "http://x", "model": "m", "temperature": 0}
    )
    assert load_suite(write_suite(tmp_path / "s", suite)).suite.target.type == "openai_compat"


@pytest.mark.parametrize(
    "run",
    [{"mode": "fast"}, {"fast": True}],
)
def test_fast_cannot_be_enabled_in_config(tmp_path: Path, run: dict[str, object]) -> None:
    with pytest.raises(ConfigError, match="--fast"):
        load_suite(write_suite(tmp_path / "s", basic_suite(run=run)))


def test_fast_cannot_be_enabled_with_set(tmp_path: Path) -> None:
    path = write_suite(tmp_path / "s", basic_suite())
    with pytest.raises(ConfigError, match="--fast"):
        load_suite(path, ["run.mode=fast"])


def test_overrides(tmp_path: Path) -> None:
    path = write_suite(
        tmp_path / "s", basic_suite(target={"type": "anthropic", "model": "claude-haiku-5-5"})
    )
    loaded = load_suite(path, ["target.model=claude-sonnet-5-5", "run.repeats=3"])
    assert loaded.suite.target.type == "anthropic"
    assert loaded.suite.target.model == "claude-sonnet-5-5"
    assert loaded.suite.run.repeats == 3


def test_parse_override_errors() -> None:
    with pytest.raises(ConfigError, match="key=value"):
        parse_override("novalue")
    with pytest.raises(ConfigError, match="empty key"):
        parse_override("=1")
    with pytest.raises(ConfigError, match="cannot parse"):
        parse_override("a=[1")
    assert parse_override("a.b=null") == (["a", "b"], None)
    assert parse_override("a=") == (["a"], "")
    assert parse_override("t=answer: {{ input }}") == (["t"], "answer: {{ input }}")
    assert parse_override("t=key: value") == (["t"], "key: value")
    assert parse_override("t={a: 1}") == (["t"], {"a": 1})
    assert parse_override("t=[1, 2]") == (["t"], [1, 2])


def test_apply_overrides_creates_and_rejects_lists() -> None:
    raw: dict[str, object] = {"x": [1, 2]}
    assert apply_overrides(raw, ["a.b.c=1"])["a"] == {"b": {"c": 1}}
    with pytest.raises(ConfigError, match="not a mapping"):
        apply_overrides({"x": {"y": [1]}}, ["x.y.z=1"])


def test_chain_target(tmp_path: Path) -> None:
    suite = basic_suite(
        target={
            "type": "chain",
            "steps": {
                "classify": {"model": "claude-haiku-5-5"},
                "answer": {
                    "model": "claude-sonnet-5-5",
                    "model_by": {"from": "classify", "map": {"simple": "claude-haiku-5-5"}},
                },
            },
        },
        scorers=[
            {"type": "classification", "labels": ["simple", "complex"], "step": "classify"},
            {"type": "contains", "values": ["x"]},
        ],
    )
    loaded = load_suite(write_suite(tmp_path / "s", suite))
    assert isinstance(loaded.suite.target, ChainTarget)
    assert loaded.suite.target.steps["answer"].model_by is not None
    # routing can be switched off from the command line
    loaded2 = load_suite(
        tmp_path / "s" / "suite.yaml",
        ["target.steps.classify.enabled=false", "target.steps.answer.model_by=null"],
    )
    assert isinstance(loaded2.suite.target, ChainTarget)
    assert loaded2.suite.target.steps["answer"].model_by is None


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ({"type": "chain", "steps": {}}, "at least one step"),
        ({"type": "chain", "steps": {"a": {"enabled": False}}}, "all steps are disabled"),
        (
            {
                "type": "chain",
                "steps": {"a": {"model_by": {"from": "b", "map": {}}}, "b": {}},
            },
            "earlier step",
        ),
        ({"type": "python", "function": "not a path"}, "package.module:function"),
        ({"type": "command", "command": []}, "command"),
        ({"type": "nope"}, "type"),
    ],
)
def test_bad_targets(tmp_path: Path, target: dict[str, object], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_suite(write_suite(tmp_path / "s", basic_suite(target=target)))


@pytest.mark.parametrize(
    ("scorers", "message"),
    [
        ([{"type": "exact"}, {"type": "exact"}], "duplicate name"),
        ([{"type": "exact", "step": "x"}], "only valid for a chain"),
        ([{"type": "regex", "pattern": "("}], "invalid pattern"),
        ([{"type": "json_schema"}], "exactly one"),
        (
            [{"type": "classification", "labels": ["a", "b"], "aliases": {"x": "c"}}],
            "unknown labels",
        ),
        (
            [
                {
                    "type": "classification",
                    "labels": ["a", "b"],
                    "critical": {"expected": "a", "predicted": "z"},
                }
            ],
            "critical",
        ),
    ],
)
def test_bad_scorers(tmp_path: Path, scorers: list[dict[str, object]], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_suite(write_suite(tmp_path / "s", basic_suite(scorers=scorers)))


def test_unknown_chain_step_in_scorer(tmp_path: Path) -> None:
    suite = basic_suite(
        target={"type": "chain", "steps": {"a": {}}},
        scorers=[{"type": "exact", "step": "zzz"}],
    )
    with pytest.raises(ConfigError, match="unknown chain step"):
        load_suite(write_suite(tmp_path / "s", suite))


def test_gates(tmp_path: Path) -> None:
    suite = basic_suite(
        scorers=[
            {
                "type": "classification",
                "labels": ["safe", "unsafe"],
                "critical": {"expected": "unsafe", "predicted": "safe"},
            },
            {"type": "judge", "name": "format", "criteria": "one word"},
        ],
        gates={
            "accuracy": {"min": 0.9},
            "critical_rate": {"max": 0.02},
            "regression": {"max_drop": 0.03},
            "scorers.format.pass_rate": {"min": 0.95},
            "cost_per_item_usd": {"max": 0.002},
        },
    )
    loaded = load_suite(write_suite(tmp_path / "s", suite))
    assert set(loaded.suite.gates) >= {"accuracy", "regression"}


@pytest.mark.parametrize(
    ("gates", "message"),
    [
        ({"nope": {"min": 1}}, "unknown metric"),
        ({"accuracy": {}}, "needs `min`, `max` or `max_drop`"),
        ({"accuracy": {"max_drop": 0.1}}, "needs `min` or `max`"),
        ({"regression": {"min": 0.1}}, "needs `max_drop`"),
        ({"regression": {"max_drop": 0.1, "metric": "zzz"}}, "unknown metric"),
        ({"critical_rate": {"max": 0.1}}, "classification scorer with `critical`"),
        ({"scorers.nope.pass_rate": {"min": 0.1}}, "unknown metric"),
    ],
)
def test_bad_gates(tmp_path: Path, gates: dict[str, object], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_suite(write_suite(tmp_path / "s", basic_suite(gates=gates)))
