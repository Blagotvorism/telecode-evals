"""Targets: what is being evaluated (SPEC §5)."""

from __future__ import annotations

from telecode_evals.config import (
    AnthropicTarget,
    ChainTarget,
    CommandTarget,
    HttpTarget,
    LoadedSuite,
    MockTarget,
    OpenAICompatTarget,
    PythonTarget,
)
from telecode_evals.targets.anthropic import AnthropicClaudeTarget
from telecode_evals.targets.base import ClaudeTarget, Target
from telecode_evals.targets.chain import ChainClaudeTarget
from telecode_evals.targets.command import CommandTargetImpl
from telecode_evals.targets.http import HttpTargetImpl
from telecode_evals.targets.mock import MockTargetImpl
from telecode_evals.targets.openai_compat import OpenAICompatTargetImpl
from telecode_evals.targets.python import PythonTargetImpl


def make_target(loaded: LoadedSuite) -> ClaudeTarget | Target:
    config = loaded.suite.target
    if isinstance(config, AnthropicTarget):
        return AnthropicClaudeTarget(config, loaded)
    if isinstance(config, ChainTarget):
        return ChainClaudeTarget(config, loaded)
    if isinstance(config, CommandTarget):
        return CommandTargetImpl(config, loaded)
    if isinstance(config, PythonTarget):
        return PythonTargetImpl(config, loaded)
    if isinstance(config, HttpTarget):
        return HttpTargetImpl(config)
    if isinstance(config, OpenAICompatTarget):
        return OpenAICompatTargetImpl(config, loaded)
    assert isinstance(config, MockTarget)
    return MockTargetImpl()


__all__ = ["ClaudeTarget", "Target", "make_target"]
