"""A project entry point in answer mode (e.g. FAKE_LLM=1): answers by itself."""

import json
import os
import sys

item = json.loads(sys.stdin.read())
mode = item.get("meta", {}).get("entry", "json")
if mode == "env":
    # shows what the engine told the entry point: repeat number and mock flag
    print(f"repeat={os.environ.get('TCEVALS_REPEAT')} mock={os.environ.get('TCEVALS_MOCK', '0')}")
elif mode == "text":
    print(f"plain {item['input']} ✓")
elif mode == "error":
    print(json.dumps({"error": "no knowledge base"}))
elif mode == "sleep":
    import time

    time.sleep(5)
else:
    print(
        json.dumps(
            {
                "output": f"{os.environ.get('GREETING', 'hi')}, {item['input']}",
                "model": "claude-haiku-5-5",
                "input_tokens": 10,
                "output_tokens": 2,
            },
            ensure_ascii=False,
        )
    )
