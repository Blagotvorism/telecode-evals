"""A project entry point in request mode: builds Claude requests, never calls the API."""

import json
import sys

payload = json.loads(sys.stdin.read())
item = payload["item"]
step = payload["step"]
mode = item.get("meta", {}).get("entry", "single")

if mode == "fail":
    sys.stderr.write("project crashed\n")
    sys.exit(3)
if mode == "garbage":
    print(
        json.dumps(
            {
                "anthropic_request": {
                    "model": "claude-haiku-5-5",
                    "temperature": 0,
                    "max_tokens": 5,
                    "messages": [],
                }
            }
        )
    )
    sys.exit(0)
if mode == "local":
    print(json.dumps({"done": True, "output": "answered locally", "usage": []}))
    sys.exit(0)
if mode == "two-step" and step == 1:
    first = payload["previous"][0]["text"]
    print(
        json.dumps(
            {
                "step": "polish",
                "anthropic_request": {
                    "model": "claude-sonnet-5-5",
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": f"polish: {first}"}],
                },
            }
        )
    )
    sys.exit(0)
if step >= 1:
    print(json.dumps({"done": True, "output": payload["previous"][-1]["text"].upper()}))
    sys.exit(0)
print(
    json.dumps(
        {
            "step": "draft",
            "anthropic_request": {
                "model": "claude-haiku-5-5",
                "max_tokens": 64,
                "system": "Project prompt (same code as production).",
                "messages": [{"role": "user", "content": item["input"]}],
            },
        },
        ensure_ascii=False,
    )
)
