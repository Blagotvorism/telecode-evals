"""A fake Anthropic API behind ``httpx2.MockTransport`` (the SDK uses httpx2, not httpx).

It serves ``/v1/messages`` (fast run) and ``/v1/messages/batches`` (create, retrieve,
results, cancel). ``answer(params)`` decides what the model says for a request.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx2

Answer = Callable[[dict[str, Any]], Any]


def last_user_text(params: dict[str, Any]) -> str:
    content = params["messages"][-1]["content"]
    return content if isinstance(content, str) else json.dumps(content)


def echo_answer(params: dict[str, Any]) -> Any:
    return last_user_text(params)


@dataclass
class FakeAnthropic:
    answer: Answer = echo_answer
    polls_before_end: int = 1
    input_tokens: int = 100
    output_tokens: int = 5
    message_calls: list[dict[str, Any]] = field(default_factory=list)
    batches: dict[str, dict[str, Any]] = field(default_factory=dict)
    direct_failures: list[int] = field(default_factory=list)
    batch_create_failures: list[int] = field(default_factory=list)
    requests_seen: list[str] = field(default_factory=list)
    canceled: list[str] = field(default_factory=list)

    # -- helpers ---------------------------------------------------------------------

    def factory(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self.handler))

    def _message(self, params: dict[str, Any], reply: Any = None) -> dict[str, Any]:
        if reply is None:
            reply = self.answer(params)
        if not isinstance(reply, dict):
            reply = {"text": str(reply)}
        message = {
            "id": f"msg_{len(self.message_calls)}",
            "type": "message",
            "role": "assistant",
            "model": params.get("model", "claude-haiku-5-5"),
            "content": [{"type": "text", "text": reply.get("text", "")}],
            "stop_reason": reply.get("stop_reason", "end_turn"),
            "stop_sequence": None,
            "usage": reply.get(
                "usage",
                {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens},
            ),
        }
        if "stop_details" in reply:
            message["stop_details"] = reply["stop_details"]
        return message

    def _batch_body(self, batch_id: str) -> dict[str, Any]:
        batch = self.batches[batch_id]
        ended = batch["polls"] >= self.polls_before_end or batch_id in self.canceled
        count = len(batch["requests"])
        return {
            "id": batch_id,
            "type": "message_batch",
            "processing_status": "ended" if ended else "in_progress",
            "request_counts": {
                "processing": 0 if ended else count,
                "succeeded": count if ended else 0,
                "errored": 0,
                "canceled": 0,
                "expired": 0,
            },
            "created_at": "2026-12-22T00:00:00Z",
            "expires_at": "2026-12-23T00:00:00Z",
            "ended_at": "2026-12-22T00:10:00Z" if ended else None,
            "archived_at": None,
            "cancel_initiated_at": None,
            "results_url": f"https://api.anthropic.com/v1/messages/batches/{batch_id}/results",
        }

    def _result(self, request: dict[str, Any]) -> dict[str, Any]:
        params = request["params"]
        reply = self.answer(params)
        if isinstance(reply, dict) and "batch_error" in reply:
            return {
                "custom_id": request["custom_id"],
                "result": {
                    "type": "errored",
                    "error": {
                        "type": "error",
                        "error": {"type": reply["batch_error"], "message": "boom"},
                    },
                },
            }
        if isinstance(reply, dict) and reply.get("expired"):
            return {"custom_id": request["custom_id"], "result": {"type": "expired"}}
        if isinstance(reply, dict) and reply.get("canceled"):
            return {"custom_id": request["custom_id"], "result": {"type": "canceled"}}
        if isinstance(reply, dict) and reply.get("missing"):
            return {"custom_id": "unknown", "result": {"type": "canceled"}}
        return {
            "custom_id": request["custom_id"],
            "result": {"type": "succeeded", "message": self._message(params, reply)},
        }

    # -- transport -------------------------------------------------------------------

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        self.requests_seen.append(f"{request.method} {path}")
        if request.method == "POST" and path == "/v1/messages":
            params = json.loads(request.content)
            if self.direct_failures:
                status = self.direct_failures.pop(0)
                return httpx2.Response(
                    status,
                    json={
                        "type": "error",
                        "error": {"type": "rate_limit_error", "message": "slow"},
                    },
                    headers={"retry-after": "0"},
                )
            self.message_calls.append(params)
            return httpx2.Response(200, json=self._message(params))
        if request.method == "POST" and path == "/v1/messages/batches":
            if self.batch_create_failures:
                status = self.batch_create_failures.pop(0)
                return httpx2.Response(
                    status, json={"type": "error", "error": {"type": "api_error", "message": "x"}}
                )
            body = json.loads(request.content)
            batch_id = f"msgbatch_{len(self.batches) + 1:03d}"
            self.batches[batch_id] = {"requests": body["requests"], "polls": 0}
            return httpx2.Response(200, json=self._batch_body(batch_id))
        match = re.fullmatch(r"/v1/messages/batches/([\w-]+)(/results|/cancel)?", path)
        if match:
            batch_id, tail = match.groups()
            if batch_id not in self.batches:
                return httpx2.Response(
                    404,
                    json={"type": "error", "error": {"type": "not_found_error", "message": "no"}},
                )
            if tail == "/cancel":
                self.canceled.append(batch_id)
                return httpx2.Response(200, json=self._batch_body(batch_id))
            if tail == "/results":
                lines = [json.dumps(self._result(r)) for r in self.batches[batch_id]["requests"]]
                return httpx2.Response(
                    200,
                    content=("\n".join(lines) + "\n").encode(),
                    headers={"content-type": "application/binary"},
                )
            self.batches[batch_id]["polls"] += 1
            return httpx2.Response(200, json=self._batch_body(batch_id))
        return httpx2.Response(404, json={"error": {"type": "not_found_error", "message": path}})

    @property
    def batch_params(self) -> list[dict[str, Any]]:
        return [r["params"] for b in self.batches.values() for r in b["requests"]]
