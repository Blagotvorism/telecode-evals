"""Telecode Evals entry point for a Python project.

Two ways to plug it in:

* ``target: python`` with ``function: evals.eval_entry:build`` — the function gets the example
  (and the list of earlier step results) and returns ``{"anthropic_request": {...}}``; the
  engine sends it in a Message Batch (or as a regular call with ``--fast``).
* ``target: command`` with ``command: ["python", "evals/eval-entry.py"]`` — the same protocol
  over stdin/stdout as in eval-entry.ts.

Call the SAME code as production (prompt building, retrieval, routing); skip Telegram, the
database and payments. Never send temperature/top_p/top_k and never end with an assistant turn.
"""

from __future__ import annotations

import json
import sys
from typing import Any

# TODO 1: from myproject.classifier import build_classifier_request


def build_request(example: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": "claude-haiku-5-5",
        "max_tokens": 1024,
        "system": "TODO: the production system prompt",
        "messages": [{"role": "user", "content": str(example["input"])}],
        "output_config": {"effort": "low"},
    }


def finish(previous: list[dict[str, Any]]) -> Any:
    # TODO 2: post-process the answer like production does
    return previous[-1]["text"] if previous else ""


def build(item: Any, previous: list[Any]) -> Any:
    """For ``target: python``: one request, then the post-processed answer."""
    if not previous:
        return {"step": "main", "anthropic_request": build_request(item.model_dump())}
    return {"output": finish([p.model_dump() for p in previous])}


def main() -> None:
    """For ``target: command``."""
    payload = json.loads(sys.stdin.read())
    if "item" in payload:
        if payload["step"] == 0:
            answer = {"step": "main", "anthropic_request": build_request(payload["item"])}
        else:
            answer = {"done": True, "output": finish(payload["previous"])}
    else:  # answer mode, e.g. FAKE_LLM=1: no model call
        answer = {"output": f"TODO: deterministic answer for {payload['id']}"}
    sys.stdout.write(json.dumps(answer, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
