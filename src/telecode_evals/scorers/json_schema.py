from __future__ import annotations

import json
from typing import Any

import jsonschema

from telecode_evals.config import JsonSchemaScorer, LoadedSuite
from telecode_evals.dataset import Item
from telecode_evals.records import Score
from telecode_evals.scorers.base import answer_value, as_json, passed
from telecode_evals.targets.base import Response


class JsonSchema:
    def __init__(self, config: JsonSchemaScorer, loaded: LoadedSuite) -> None:
        self.name = config.name or config.type
        self.step = config.step
        schema: dict[str, Any]
        if config.schema_file:
            schema = json.loads(loaded.resolve(config.schema_file).read_text(encoding="utf-8"))
        else:
            schema = config.schema_ or {}
        validator_cls = jsonschema.validators.validator_for(schema)
        validator_cls.check_schema(schema)
        self.validator = validator_cls(schema)

    def score(self, item: Item, response: Response) -> Score:
        try:
            data = as_json(answer_value(response, self.step))
        except ValueError:
            return passed(False, reason="answer is not valid JSON")
        errors = sorted(self.validator.iter_errors(data), key=lambda e: list(e.path))
        if errors:
            first = errors[0]
            where = "/".join(str(p) for p in first.path) or "(root)"
            return passed(False, reason=f"{where}: {first.message}")
        return passed(True)
