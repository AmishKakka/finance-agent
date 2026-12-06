"""Print routing-eval metrics: python -m finance_v2.eval"""

from __future__ import annotations

import asyncio
import json

from .harness import evaluate, summary_record


def main() -> None:
    summary = asyncio.run(evaluate())
    print(json.dumps(summary_record(summary), indent=2))
    if summary["failures"]:
        print(json.dumps(summary["failures"], indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
