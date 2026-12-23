"""Stands in for a command-line client in tests: `client.py PLAN SYSTEM`, text on stdin.

PLAN is a JSON file that says how to reply. Each call is logged beside it.
`answers` is a list of [text, answer] pairs: the first whose text is in the input wins.
"""

import json
import os
import sys
import time
from pathlib import Path


def main() -> int:
    plan_path = Path(sys.argv[1])
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    said = sys.stdin.read()
    started = time.time()
    time.sleep(plan.get("delay", 0))
    call = {
        "system": sys.argv[2],
        "said": said,
        "env": sorted(os.environ),
        "cwd": os.getcwd(),
        "files": os.listdir(),
        "started": started,
        "ended": time.time(),
    }
    with plan_path.with_suffix(".log").open("a", encoding="utf-8") as log:
        log.write(json.dumps(call) + "\n")

    if "raw" in plan:
        print(plan["raw"])
        return plan.get("exit", 0)
    failing = plan.get("fail_on")
    failed = failing is not None and failing in said
    answer = next(
        (given for text, given in plan.get("answers", []) if text in said),
        plan.get("answer", '{"labels": ["other"]}'),
    )
    reply = {
        "is_error": failed,
        "api_error_status": plan.get("status") if failed else None,
        "result": plan["problem"] if failed else answer,
        "usage": {
            "input_tokens": 2,
            "cache_creation_input_tokens": 600,
            "cache_read_input_tokens": 40,
            "output_tokens": 9,
        },
        "modelUsage": {name: {} for name in plan.get("models", ["fake-model"])},
    }
    print(json.dumps(reply))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
