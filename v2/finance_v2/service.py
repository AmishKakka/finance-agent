"""One shared ADK runner for the process, one session per request.

The runner and the toolset live for the process. The session is deleted when
the request finishes so evidence does not accumulate in the in-memory session
store. A lock serializes runs: one evidence set resident at a time. That is
the memory choice. Throughput comes from more processes, not from a larger heap.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field

from google.adk.runners import InMemoryRunner
from google.genai import types

from .agents.tools import EvidenceToolset, build_toolset
from .agents.workflow import APP_NAME, build_workflow, pop_runtime, push_runtime
from .cache import TtlCache
from .config import Settings
from .routing.llm_fallback import ScoreClassifier
from .routing.router import RoutingDecision
from .tracking import DecisionLog


@dataclass
class ResearchResult:
    decision: RoutingDecision
    sections: list[dict] = field(default_factory=list)
    report: str = ""
    cache_status: str = "MISS"


class ResearchService:
    def __init__(
        self,
        settings: Settings,
        toolset: EvidenceToolset | None = None,
        classifier: ScoreClassifier | None = None,
        log: DecisionLog | None = None,
    ) -> None:
        self.settings = settings
        self.toolset = toolset or build_toolset(settings.tools, settings.evidence_chars)
        self.classifier = classifier
        self.report_agent = _report_agent(settings)
        self.log = log or DecisionLog()
        self.runner = InMemoryRunner(node=build_workflow(), app_name=APP_NAME)
        self._lock = asyncio.Lock()
        self.brief_cache: TtlCache[dict] = TtlCache(
            max_entries=settings.cache_max_entries,
            max_bytes=settings.cache_max_bytes,
            ttl_seconds=settings.cache_ttl_seconds,
        )
        self.followup_cache: TtlCache[dict] = TtlCache(
            max_entries=settings.cache_max_entries,
            max_bytes=settings.cache_max_bytes,
            ttl_seconds=settings.followup_ttl_seconds,
        )

    async def research(self, ticker: str, query: str, exchange: str = "") -> ResearchResult:
        async with self._lock:
            token = push_runtime(self)
            try:
                return await self._run(ticker, query, exchange)
            finally:
                pop_runtime(token)

    async def stream(self, ticker: str, query: str, exchange: str = ""):
        async with self._lock:
            token = push_runtime(self)
            try:
                async for event in self._stream(ticker, query, exchange):
                    yield event
            finally:
                pop_runtime(token)

    async def _run(self, ticker: str, query: str, exchange: str) -> ResearchResult:
        decision: RoutingDecision | None = None
        sections: list[dict] = []
        report = ""
        async for event in self._stream(ticker, query, exchange):
            kind = event.get("type")
            if kind == "routing":
                decision = _decision_from_payload(event["decision"])
            elif kind == "section":
                sections.append(event["section"])
            elif kind == "report":
                report = event["content"]
        if decision is None:
            raise RuntimeError("The workflow finished without a routing decision.")
        return ResearchResult(decision=decision, sections=sections, report=report)

    async def _stream(self, ticker: str, query: str, exchange: str):
        user_id = "research"
        session_id = uuid.uuid4().hex
        await self.runner.session_service.create_session(
            app_name=APP_NAME,
            user_id=user_id,
            session_id=session_id,
            state={
                "ticker": ticker.strip().upper(),
                "query": query.strip(),
                "exchange": exchange.strip().upper(),
            },
        )
        try:
            yielded_report = False
            async for event in self.runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=types.UserContent(
                    parts=[types.Part(text=query.strip() or ticker or "research")]
                ),
            ):
                output = getattr(event, "output", None)
                if isinstance(output, dict) and "selected" in output and "scores" in output:
                    yield {"type": "routing", "decision": output}
                elif isinstance(output, dict) and output.get("agent"):
                    yield {"type": "section", "section": output}
                elif isinstance(output, str) and output.strip() and not yielded_report:
                    yielded_report = True
                    for chunk in _chunks(output, 48):
                        yield {"type": "token", "content": chunk}
                    yield {"type": "report", "content": output}
            yield {"type": "done"}
        finally:
            await self.runner.session_service.delete_session(
                app_name=APP_NAME,
                user_id=user_id,
                session_id=session_id,
            )


def _report_agent(settings: Settings):
    if not settings.gemini_api_key:
        return None
    from .agents.report_agent import build_report_agent

    return build_report_agent(settings.report_model)


def _chunks(text: str, size: int):
    for index in range(0, len(text), size):
        yield text[index : index + size]


def _decision_from_payload(payload: dict) -> RoutingDecision:
    return RoutingDecision(
        run_id=str(payload.get("run_id") or ""),
        query=str(payload.get("query") or ""),
        ticker=str(payload.get("ticker") or ""),
        exchange=str(payload.get("exchange") or ""),
        scores=dict(payload.get("scores") or {}),
        embedding_scores=dict(payload.get("embedding_scores") or {}),
        selected=list(payload.get("selected") or []),
        threshold=float(payload.get("threshold") or 0),
        stage=str(payload.get("stage") or ""),
        fallback=bool(payload.get("fallback")),
        corrections=list(payload.get("corrections") or []),
        tool_plan={
            str(key): list(value)
            for key, value in dict(payload.get("tool_plan") or {}).items()
        },
        advice_seeking=bool(payload.get("advice_seeking")),
        latency_ms=float(payload.get("latency_ms") or 0),
        llm_error=str(payload.get("llm_error") or ""),
    )
