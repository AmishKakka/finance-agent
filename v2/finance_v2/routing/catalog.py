"""Specialist catalog. Descriptions are the embedding prototypes.

The five specialists match v1. Tool plans are dependencies of an agent, not
extra routed agents: EDGAR runs inside financials, the same place v1 put it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class AgentSpec:
    name: str
    description: str
    requires_symbol: bool
    patterns: tuple[tuple[re.Pattern[str], float], ...]
    tools: tuple[str, ...]


def _compile(pairs: list[tuple[str, float]]) -> tuple[tuple[re.Pattern[str], float], ...]:
    return tuple((re.compile(pattern, re.IGNORECASE), weight) for pattern, weight in pairs)


AGENTS: dict[str, AgentSpec] = {
    "news": AgentSpec(
        name="news",
        description=(
            "recent news events announcements headlines catalysts product launches "
            "what happened today press release"
        ),
        requires_symbol=False,
        patterns=_compile(
            [
                (r"\b(news|headlines?|announcements?|catalysts?|press release)\b", 0.86),
                (r"\b(today|this week|breaking|just announced)\b", 0.58),
                (r"\b(what happened|recent events)\b", 0.78),
                (r"\blatest\b", 0.42),
                (r"\bfilings?\b", 0.62),
            ]
        ),
        tools=("tavily_news",),
    ),
    "financials": AgentSpec(
        name="financials",
        description=(
            "income statement balance sheet cash flow earnings revenue profit "
            "margin quarterly results 10-Q 10-K filing figures debt equity"
        ),
        requires_symbol=True,
        patterns=_compile(
            [
                (r"\b(income statement|balance sheet|cash flow|free cash|10-k|10-q|8-k)\b", 0.92),
                (r"\b(revenue|net income|eps|earnings|profit|margin|gross)\b", 0.78),
                (r"\bq[1-4]\b", 0.82),
                (r"\b(quarters?|quarterly|results|fiscal)\b", 0.72),
                (r"\bfilings?\b", 0.7),
                (r"\b(debt|assets|liabilities|equity|capex)\b", 0.74),
                (r"\b(promoter pledge|pledged?|cfo\s*/\s*pat|red flags?|hygiene|leverage)\b", 0.76),
            ]
        ),
        tools=("yfinance_statements", "edgar_facts"),
    ),
    "outlook": AgentSpec(
        name="outlook",
        description=(
            "analyst recommendations price target revenue estimate growth outlook "
            "consensus upside future expectations"
        ),
        requires_symbol=True,
        patterns=_compile(
            [
                (r"\b(price targets?|analysts?|recommendations?|consensus|estimates?)\b", 0.86),
                (r"\b(growth outlook|future outlook|upside)\b", 0.74),
                (r"\boutlook\b", 0.7),
            ]
        ),
        tools=("yfinance_outlook",),
    ),
    "sector": AgentSpec(
        name="sector",
        description=(
            "sector industry peers competitive landscape trends mining "
            "semiconductor banking market"
        ),
        requires_symbol=False,
        patterns=_compile(
            [
                (r"\b(sectors?|industr(?:y|ies)|peers|competitive landscape)\b", 0.86),
                (r"\b(mining|semiconductors?|banking)\b", 0.48),
            ]
        ),
        tools=("tavily_sector",),
    ),
    "general": AgentSpec(
        name="general",
        description=(
            "what the company does overview business description company profile "
            "tell me about this company"
        ),
        requires_symbol=False,
        patterns=_compile(
            [
                (r"\bwhat (?:does|do) (?:it|they|the company|this company|[a-z]{1,6})\b", 0.9),
                (r"\bwhat it does\b", 0.92),
                (r"\b(overview|business description|tell me about|company profile)\b", 0.84),
                (r"\bwhat is this company\b", 0.88),
            ]
        ),
        tools=("profile", "tavily_overview"),
    ),
}

AGENT_NAMES: tuple[str, ...] = tuple(AGENTS)

# Company-specific agents that cannot fetch anything without a symbol.
SYMBOL_REQUIRED = tuple(name for name, spec in AGENTS.items() if spec.requires_symbol)

ADVICE_PATTERN = re.compile(
    r"\b(?:should\s+i\s+(?:buy|sell|hold|invest|exit|add)|"
    r"target\s+price|stop[\s-]?loss|good\s+time\s+to\s+buy|"
    r"worth\s+buying|multibagger|buy\s+or\s+sell|entry\s+point|can\s+i\s+buy)\b",
    re.IGNORECASE,
)

PERIOD_PATTERN = re.compile(
    r"\bq[1-4]\b|\b(?:quarter|10-q|10-k|fiscal|results|earnings)\b",
    re.IGNORECASE,
)
