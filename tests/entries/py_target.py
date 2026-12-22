from __future__ import annotations

from typing import Any

from telecode_evals.targets.base import Response, Usage


def answer(item: Any) -> Any:
    kind = item.meta.get("kind")
    if kind == "response":
        return Response(
            output="from response",
            usage=[Usage(model="claude-haiku-5-5", input_tokens=10, output_tokens=1)],
        )
    if kind == "dict":
        return {
            "output": "from dict",
            "model": "claude-haiku-5-5",
            "input_tokens": 3,
            "output_tokens": 1,
        }
    if kind == "raise":
        raise RuntimeError("bad input")
    if kind == "request":
        return {
            "anthropic_request": {
                "model": "claude-haiku-5-5",
                "max_tokens": 10,
                "messages": [{"role": "user", "content": item.input}],
            }
        }
    if kind == "bad-request":
        return {
            "anthropic_request": {
                "model": "x",
                "max_tokens": 1,
                "top_k": 3,
                "messages": [{"role": "user", "content": "q"}],
            }
        }
    return f"plain {item.input}"


async def two_steps(item: Any, previous: list[Any]) -> Any:
    if not previous:
        return {
            "step": "s1",
            "anthropic_request": {
                "model": "claude-haiku-5-5",
                "max_tokens": 10,
                "messages": [{"role": "user", "content": item.input}],
            },
        }
    return None


not_a_function = 5
