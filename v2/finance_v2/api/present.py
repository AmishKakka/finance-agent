"""Map a research result onto the KiteBrief bundle and follow-up slice.

The extension's TypeScript types are the contract. Fields the starter cannot
fill from public US filings stay null or empty, with dataCompleteness set so
the panel renders an honest gap instead of a fabricated fundamental.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from ..routing.router import RoutingDecision
from ..service import ResearchResult

SEBI_DISCLAIMER = (
    "Information compiled from public sources for educational research only. "
    "Not SEBI-registered investment advice."
)

_KITE_AGENTS = {
    "financials": "fundamentals",
    "outlook": "fundamentals",
    "general": "fundamentals",
    "news": "news_filings",
    "sector": "news_filings",
}


def kite_selected_agents(selected: list[str]) -> list[str]:
    ordered = []
    for name in selected:
        mapped = _KITE_AGENTS.get(name)
        if mapped and mapped not in ordered:
            ordered.append(mapped)
    return ordered or ["fundamentals"]


def kite_route(decision: RoutingDecision) -> str:
    text = decision.query.lower()
    selected = set(decision.selected)
    if any(token in text for token in ("red flag", "pledge", "hygiene", "leverage")):
        return "RED_FLAGS"
    if "bear" in text or "downside" in text:
        return "BEAR_CASE"
    if "news" in selected and "financials" not in selected and "outlook" not in selected:
        return "FILINGS_CATALYSTS"
    if selected <= {"financials"} or (
        "financials" in selected and "outlook" not in selected and "news" not in selected
    ):
        return "FUNDAMENTALS"
    if "news" in selected and "financials" in selected:
        return "FILINGS_CATALYSTS"
    return "CUSTOM"


def _cache_status(status: str) -> str:
    if status in {"HIT", "COALESCED"}:
        return "HIT"
    if status == "STALE_FALLBACK":
        return "STALE_FALLBACK"
    return "MISS"


def to_bundle(
    result: ResearchResult,
    *,
    ticker: str,
    exchange: str,
    company_name: str,
    cache_status: str,
    ttl_seconds: int,
    tools_mode: str,
) -> dict:
    now = datetime.now(timezone.utc)
    expires = now + timedelta(seconds=ttl_seconds)
    news = [
        section["raw"]
        for section in result.sections
        if section.get("agent") == "news" and section.get("raw")
    ]
    warnings = [
        f"Routed to {', '.join(result.decision.selected) or 'none'} "
        f"({result.decision.stage}, confidence {result.decision.confidence:.2f}).",
        "Fundamentals, analyst buckets, and ValuePickr debate are not filled by this starter.",
    ]
    if tools_mode != "live":
        warnings.append("Evidence tools are offline fixtures, not live market data.")
    if result.decision.advice_seeking:
        warnings.append("The question asked for a buy or sell decision. The note refuses that.")
    return {
        "ticker": ticker,
        "exchange": exchange,
        "companyName": company_name or ticker,
        "fetchedAt": now.isoformat(),
        "expiresAt": expires.isoformat(),
        "dataCompleteness": "PARTIAL_NO_FUNDAMENTALS",
        "fundamentals": None,
        "analystConsensus": None,
        "futureOutlook": None,
        "catalystsAndFilings": [],
        "communityDebate": {"bullPoints": [], "bearPoints": []},
        "baseReport": {
            "executiveSnapshot": result.report,
            "whatsDrivingItNow": news[:3],
            "hygieneFlags": [],
            "streetDebateSummary": {"bull": [], "bear": []},
        },
        "cacheStatus": _cache_status(cache_status),
        "warnings": warnings,
    }


def to_followup(
    result: ResearchResult,
    *,
    ticker: str,
    exchange: str,
    company_name: str,
) -> dict:
    decision = result.decision
    rationale = (
        f"v2 {decision.stage} selected {', '.join(decision.selected)} "
        f"at threshold {decision.threshold:.2f}."
    )
    if decision.corrections:
        rationale += " " + " ".join(decision.corrections)
    return {
        "ticker": ticker,
        "exchange": exchange,
        "companyName": company_name or ticker,
        "routing": {
            "route": kite_route(decision),
            "selectedAgents": kite_selected_agents(decision.selected),
            "confidence": round(decision.confidence, 4),
            "rationale": rationale,
        },
        "contextMarkdown": result.report,
        "citations": [],
        "cloudAnswer": result.report,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
    }
