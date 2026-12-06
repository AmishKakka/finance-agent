"""Evidence tools. The default set is offline. Live clients import on first use.

v1 imports yfinance, Tavily, Polars, and LangChain when the process starts,
including for a question that only needs sector news. Live tools below import
those clients inside the method that needs them.
"""

from __future__ import annotations

from typing import Protocol

from ..memory import bound_text


class EvidenceToolset(Protocol):
    async def news(self, ticker: str, query: str) -> str: ...

    async def financials(self, ticker: str, query: str, include_edgar: bool) -> str: ...

    async def outlook(self, ticker: str, query: str) -> str: ...

    async def sector(self, ticker: str, query: str) -> str: ...

    async def general(self, ticker: str, query: str) -> str: ...


class OfflineToolset:
    """Deterministic excerpts so the API and tests run without keys or network."""

    name = "offline"

    async def news(self, ticker: str, query: str) -> str:
        subject = ticker or "the market"
        return (
            f"Offline news excerpt for {subject}. Query: {query}. "
            "No live headline was fetched. Configure tools: live and TAVILY_API_KEY "
            "before treating this section as evidence."
        )

    async def financials(self, ticker: str, query: str, include_edgar: bool) -> str:
        edgar = " EDGAR line items are in the tool plan." if include_edgar else " EDGAR was not requested for this query."
        return (
            f"Offline statement excerpt for {ticker or 'unspecified'}. Query: {query}."
            f"{edgar} No filing numbers are included."
        )

    async def outlook(self, ticker: str, query: str) -> str:
        return (
            f"Offline outlook excerpt for {ticker or 'unspecified'}. Query: {query}. "
            "Analyst targets were not fetched."
        )

    async def sector(self, ticker: str, query: str) -> str:
        return (
            f"Offline sector excerpt. Query: {query}. "
            f"Company context: {ticker or 'none'}."
        )

    async def general(self, ticker: str, query: str) -> str:
        return (
            f"Offline profile excerpt for {ticker or 'the company'}. Query: {query}. "
            "Business description was not fetched from a market-data provider."
        )


class LiveToolset:
    """Lazy wrappers. Each method imports its client on first call.

    The bodies are deliberately short. They show where v1's calls move, and
    they cap the text before it enters the report. They are not on the default
    path.
    """

    name = "live"

    def __init__(self, evidence_chars: int = 4000) -> None:
        self.evidence_chars = evidence_chars
        self._tavily = None

    def _tavily_client(self):
        if self._tavily is None:
            import os

            from tavily import TavilyClient

            self._tavily = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY", ""))
        return self._tavily

    async def news(self, ticker: str, query: str) -> str:
        request = {
            "query": f"{ticker} {query}".strip(),
            "topic": "news",
            "search_depth": "basic",
            "max_results": 4,
        }
        response = self._tavily_client().search(**request)
        results = response.get("results", []) if isinstance(response, dict) else []
        lines = [
            f"{item.get('title')}: {item.get('content')}"
            for item in results
            if isinstance(item, dict)
        ]
        return bound_text("\n".join(lines) or "No news results.", self.evidence_chars)

    async def financials(self, ticker: str, query: str, include_edgar: bool) -> str:
        if not ticker:
            return "No ticker, so statements were not fetched."
        import sys

        import yfinance as yf

        from ..config import REPO_ROOT

        root = str(REPO_ROOT)
        if root not in sys.path:
            sys.path.append(root)
        from sec_edgar import fetch_statement_facts

        symbol = _yahoo_symbol(ticker)
        ticker_obj = yf.Ticker(symbol)
        income = ticker_obj.get_income_stmt(as_dict=True, freq="yearly")
        text = bound_text(f"Income statement keys: {list(income)[:8]}", self.evidence_chars)
        if include_edgar:
            # v1 cached the whole companyfacts JSON. Here the tool returns the
            # already-extracted text, and the caller bounds it again.
            facts = fetch_statement_facts(symbol.split(".")[0], query, ["income"])
            text = bound_text(f"{text}\n{facts.get('facts_text') or facts.get('error') or ''}", self.evidence_chars)
        return text

    async def outlook(self, ticker: str, query: str) -> str:
        if not ticker:
            return "No ticker, so outlook was not fetched."
        import yfinance as yf

        info = yf.Ticker(_yahoo_symbol(ticker)).get_analyst_price_targets()
        return bound_text(f"Price targets for {query}: {info}", self.evidence_chars)

    async def sector(self, ticker: str, query: str) -> str:
        response = self._tavily_client().search(
            query=query,
            topic="news",
            search_depth="basic",
            max_results=4,
        )
        results = response.get("results", []) if isinstance(response, dict) else []
        lines = [str(item.get("title")) for item in results if isinstance(item, dict)]
        return bound_text("\n".join(lines) or "No sector results.", self.evidence_chars)

    async def general(self, ticker: str, query: str) -> str:
        if not ticker:
            return f"No ticker for a profile. Query: {query}"
        import yfinance as yf

        info = yf.Ticker(_yahoo_symbol(ticker)).info or {}
        fields = ("longName", "sector", "industry", "longBusinessSummary")
        profile = {field: info.get(field) for field in fields if info.get(field)}
        return bound_text(str(profile) or "No profile fields.", self.evidence_chars)


def _yahoo_symbol(ticker: str) -> str:
    symbol = ticker.strip().upper()
    return symbol


def build_toolset(mode: str, evidence_chars: int) -> EvidenceToolset:
    if mode.strip().lower() == "live":
        return LiveToolset(evidence_chars=evidence_chars)
    return OfflineToolset()
