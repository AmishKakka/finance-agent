"""JSONL run records shaped like an ExperimentFlow MLflow run.

ExperimentFlow logs params, a config artifact, and metrics for every model
fit. A request-path router should not start an MLflow server or keep fitted
estimators in memory. The same three fields are written as one JSON object
per routing decision.
"""

from __future__ import annotations

import json
from pathlib import Path

from .routing.router import RoutingDecision


def run_record(decision: RoutingDecision, config: dict) -> dict:
    return {
        "experiment": "finance_v2_routing",
        "run_id": decision.run_id,
        "params": {
            "ticker": decision.ticker,
            "exchange": decision.exchange,
            "stage": decision.stage,
            "threshold": decision.threshold,
            "query": decision.query,
        },
        "metrics": {
            "confidence": decision.confidence,
            "selected_count": len(decision.selected),
            "fallback": 1.0 if decision.fallback else 0.0,
            "advice_seeking": 1.0 if decision.advice_seeking else 0.0,
            "latency_ms": decision.latency_ms,
        },
        "config": config,
        "selected": list(decision.selected),
        "scores": decision.scores,
        "corrections": list(decision.corrections),
        "tool_plan": decision.tool_plan,
    }


class DecisionLog:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.records: list[dict] = []

    def write(self, decision: RoutingDecision, config: dict) -> dict:
        record = run_record(decision, config)
        self.records.append(record)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record
