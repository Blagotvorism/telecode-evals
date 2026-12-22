"""``command`` scorer: a user's check script decides by its exit code (SPEC §6)."""

from __future__ import annotations

import json

from telecode_evals.config import CommandScorer, LoadedSuite
from telecode_evals.dataset import Item
from telecode_evals.records import Score
from telecode_evals.scorers.base import passed
from telecode_evals.targets.base import Response
from telecode_evals.targets.command import CommandFailed, child_env, resolve_program, run_process


class CommandCheck:
    def __init__(self, config: CommandScorer, loaded: LoadedSuite) -> None:
        self.config = config
        self.name = config.name or config.type
        self.step = config.step
        self.cwd = loaded.resolve(config.cwd) if config.cwd else loaded.base_dir
        self.argv = resolve_program(config.command, self.cwd)
        self.env = child_env(config.env)

    async def score_async(self, item: Item, response: Response) -> Score:
        payload = json.dumps(
            {"item": item.to_public(), "response": response.model_dump(mode="json")},
            ensure_ascii=False,
        )
        try:
            stdout = await run_process(
                self.argv, self.cwd, self.env, payload, self.config.timeout_s
            )
        except CommandFailed as exc:
            return passed(False, reason=str(exc))
        return passed(True, stdout=stdout.strip()[-500:])
