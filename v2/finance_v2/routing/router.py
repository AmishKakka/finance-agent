"""Multi-label router: score, threshold, dependency check, then optional LLM.

The dependency pass is the validator in ExperimentFlow's planner, validator,
executor split. It drops specialists that cannot run, records the correction,
and falls back to general when nothing legal remains.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

from ..config import Settings
from .catalog import ADVICE_PATTERN, AGENT_NAMES, AGENTS, PERIOD_PATTERN, SYMBOL_REQUIRED
from .llm_fallback import ScoreClassifier
from .scorer import score_query


@dataclass
class RoutingDecision:
    run_id: str
    query: str
    ticker: str
    exchange: str
    scores: dict[str, float]
    embedding_scores: dict[str, float]
    selected: list[str]
    threshold: float
    stage: str
    fallback: bool
    corrections: list[str] = field(default_factory=list)
    tool_plan: dict[str, list[str]] = field(default_factory=dict)
    advice_seeking: bool = False
    latency_ms: float = 0.0
    llm_error: str = ""

    @property
    def confidence(self) -> float:
        if not self.selected:
            return 0.0
        return max(self.scores.get(name, 0.0) for name in self.selected)

    def as_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "query": self.query,
            "ticker": self.ticker,
            "exchange": self.exchange,
            "scores": self.scores,
            "embedding_scores": self.embedding_scores,
            "selected": list(self.selected),
            "threshold": self.threshold,
            "stage": self.stage,
            "fallback": self.fallback,
            "corrections": list(self.corrections),
            "tool_plan": self.tool_plan,
            "advice_seeking": self.advice_seeking,
            "confidence": round(self.confidence, 4),
            "latency_ms": round(self.latency_ms, 3),
            "llm_error": self.llm_error,
        }


def _select(scores: dict[str, float], settings: Settings) -> list[str]:
    chosen = [
        name
        for name in AGENT_NAMES
        if scores.get(name, 0.0) >= settings.select_threshold
    ]
    chosen.sort(key=lambda name: scores.get(name, 0.0), reverse=True)
    return chosen[: settings.max_selected]


def _needs_llm(scores: dict[str, float], selected: list[str], settings: Settings) -> bool:
    if selected:
        return False
    top = max(scores.values(), default=0.0)
    return settings.uncertain_low <= top < settings.select_threshold


def _tool_plan(query: str, selected: list[str]) -> dict[str, list[str]]:
    plan: dict[str, list[str]] = {}
    for name in selected:
        tools = list(AGENTS[name].tools)
        if name == "financials" and not PERIOD_PATTERN.search(query):
            # Statement lines are enough. Skip the large EDGAR document.
            tools = [tool for tool in tools if tool != "edgar_facts"]
        plan[name] = tools
    return plan


def _apply_dependencies(
    query: str,
    ticker: str,
    scores: dict[str, float],
    selected: list[str],
) -> tuple[list[str], list[str], bool]:
    corrections: list[str] = []
    kept: list[str] = []
    symbol = bool(ticker.strip())
    for name in selected:
        if name in SYMBOL_REQUIRED and not symbol:
            corrections.append(f"dropped {name}: symbol required")
            continue
        kept.append(name)
    fallback = False
    if not kept:
        fallback = True
        if "general" not in kept:
            kept.append("general")
        corrections.append("no specialist cleared the threshold; using general")
        if scores.get("general", 0.0) <= 0:
            scores["general"] = 0.0
    return kept, corrections, fallback


async def route_query(
    query: str,
    ticker: str = "",
    exchange: str = "",
    settings: Settings | None = None,
    classifier: ScoreClassifier | None = None,
) -> RoutingDecision:
    settings = settings or Settings()
    started = time.perf_counter()
    text = (query or "").strip()
    symbol = (ticker or "").strip().upper()
    market = (exchange or "").strip().upper()
    scores, embeddings, channels = score_query(text, settings)
    stage = "embedding" if "embedding" in channels.values() else "lexical"
    selected = _select(scores, settings)
    llm_error = ""
    if classifier is not None and _needs_llm(scores, selected, settings):
        try:
            llm_scores = await classifier.classify_agents(text, symbol)
            for name in AGENT_NAMES:
                scores[name] = round(float(llm_scores.get(name, 0.0)), 4)
            selected = _select(scores, settings)
            stage = "llm"
        except Exception as exc:
            llm_error = f"{type(exc).__name__}: {exc}"
            stage = "lexical"
    selected, corrections, fallback = _apply_dependencies(text, symbol, scores, selected)
    if llm_error:
        corrections.append("llm fallback failed; kept the cheap decision")
    elapsed_ms = (time.perf_counter() - started) * 1000
    return RoutingDecision(
        run_id=uuid.uuid4().hex,
        query=text,
        ticker=symbol,
        exchange=market,
        scores=scores,
        embedding_scores=embeddings,
        selected=selected,
        threshold=settings.select_threshold,
        stage=stage,
        fallback=fallback,
        corrections=corrections,
        tool_plan=_tool_plan(text, selected),
        advice_seeking=bool(ADVICE_PATTERN.search(text)),
        latency_ms=elapsed_ms,
        llm_error=llm_error,
    )
