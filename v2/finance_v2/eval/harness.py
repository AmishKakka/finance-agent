"""Score the checked-in routing cases.

This file is a regression suite written with the router, not a held-out
benchmark. The harness still reports micro precision, recall, and F1 the way
an ExperimentFlow run reports metrics, and it writes one JSONL record per case
so a later held-out set can use the same function.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..config import Settings
from ..routing.router import route_query
from ..tracking import DecisionLog

CASES_PATH = Path(__file__).with_name("cases.jsonl")


def load_cases(path: Path | None = None) -> list[dict]:
    source = path or CASES_PATH
    cases = []
    for line in source.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text:
            cases.append(json.loads(text))
    return cases


def _prf(expected_sets: list[set[str]], predicted_sets: list[set[str]]) -> dict[str, float]:
    true_positive = 0
    predicted = 0
    relevant = 0
    exact = 0
    for expected, got in zip(expected_sets, predicted_sets):
        true_positive += len(expected & got)
        predicted += len(got)
        relevant += len(expected)
        if expected == got:
            exact += 1
    precision = true_positive / predicted if predicted else 0.0
    recall = true_positive / relevant if relevant else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    count = len(expected_sets)
    return {
        "cases": count,
        "exact_match": exact / count if count else 0.0,
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
    }


async def evaluate(
    settings: Settings | None = None,
    cases: list[dict] | None = None,
    log: DecisionLog | None = None,
) -> dict:
    settings = settings or Settings()
    cases = cases if cases is not None else load_cases()
    log = log or DecisionLog()
    expected_sets = []
    predicted_sets = []
    failures = []
    fallbacks = 0
    for case in cases:
        decision = await route_query(
            query=case["query"],
            ticker=case.get("ticker") or "",
            exchange=case.get("exchange") or "",
            settings=settings,
        )
        log.write(decision, settings.public_snapshot())
        expected = set(case["expected"])
        got = set(decision.selected)
        expected_sets.append(expected)
        predicted_sets.append(got)
        if decision.fallback:
            fallbacks += 1
        problems = []
        if expected != got:
            problems.append(f"selected {sorted(got)} != {sorted(expected)}")
        if "fallback" in case and bool(case["fallback"]) != decision.fallback:
            problems.append(f"fallback {decision.fallback} != {case['fallback']}")
        if "advice" in case and bool(case["advice"]) != decision.advice_seeking:
            problems.append(f"advice {decision.advice_seeking} != {case['advice']}")
        if case.get("dropped"):
            text = " ".join(decision.corrections)
            for name in case["dropped"]:
                if name not in text:
                    problems.append(f"did not record dropped {name}")
        if problems:
            failures.append({"id": case["id"], "problems": problems, "scores": decision.scores})
    metrics = _prf(expected_sets, predicted_sets)
    metrics["fallback_rate"] = fallbacks / len(cases) if cases else 0.0
    summary = {
        "experiment": "finance_v2_routing_eval",
        "metrics": {key: round(value, 4) for key, value in metrics.items()},
        "config": settings.public_snapshot(),
        "failures": failures,
        "records": len(log.records),
    }
    return summary


def summary_record(summary: dict) -> dict:
    """Same params/metrics/config shape as a single-decision run record."""
    return {
        "experiment": summary["experiment"],
        "params": {"cases": summary["metrics"]["cases"]},
        "metrics": summary["metrics"],
        "config": summary["config"],
        "corrections": [item["id"] for item in summary["failures"]],
    }
