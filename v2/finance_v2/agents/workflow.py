"""ADK workflow: route, fan out the selected specialists, then write the note.

Checked against google-adk 2.15.1:

- Workflow, not SequentialAgent or ParallelAgent. Those three are deprecated.
- A router emits a list of routes. JoinNode still waits for every predecessor
  that has an edge, including specialists the router did not select, so a
  static join cannot close a conditional fan-out.
- dispatch therefore awaits ctx.run_node for each selected specialist, on a
  sub-branch, and gathers those awaits. ADK requires rerun_on_resume=True on
  a node that calls run_node, because a resumed parent must be able to collect
  the child result.
- Sub-branches keep specialist writes off the shared session keys. dispatch
  writes the single sections list after the gather.
"""

from __future__ import annotations

import asyncio
import contextvars
from typing import Any

from google.adk import Workflow
from google.adk.workflow import START, node

from ..memory import bound_sections
from ..routing.router import route_query

_RUNTIME: contextvars.ContextVar[Any] = contextvars.ContextVar("finance_v2_runtime")

APP_NAME = "finance_v2"


def current_runtime():
    return _RUNTIME.get()


def push_runtime(runtime):
    return _RUNTIME.set(runtime)


def pop_runtime(token) -> None:
    _RUNTIME.reset(token)


def render_report(ticker: str, query: str, exchange: str, sections: list[dict], advice: bool) -> str:
    title = ticker or "the query"
    lines = [f"# Research note: {title}", "", f"Question: {query or 'symbol brief'}"]
    if exchange:
        lines.append(f"Exchange: {exchange}")
    if advice:
        lines.extend(
            [
                "",
                "This note does not say whether to buy, sell, or hold.",
            ]
        )
    if not sections:
        lines.extend(["", "No specialist evidence was collected."])
    else:
        lines.extend(["", "## Evidence"])
        for section in sections:
            score = float(section.get("probability") or 0)
            body = section.get("raw") or ""
            lines.extend(["", f"### {section.get('agent')} ({score:.2f})", body])
    if exchange in {"NSE", "BSE"}:
        lines.extend(
            [
                "",
                "Information compiled from public sources for educational research only. "
                "Not SEBI-registered investment advice.",
            ]
        )
    else:
        lines.extend(["", "Educational research only. Not investment advice."])
    return "\n".join(lines)


async def _run_tool(agent: str, payload: dict) -> str:
    runtime = current_runtime()
    tools = runtime.toolset
    ticker = payload.get("ticker") or ""
    query = payload.get("query") or ""
    plan = payload.get("tool_plan") or []
    if agent == "news":
        return await tools.news(ticker, query)
    if agent == "financials":
        return await tools.financials(ticker, query, include_edgar="edgar_facts" in plan)
    if agent == "outlook":
        return await tools.outlook(ticker, query)
    if agent == "sector":
        return await tools.sector(ticker, query)
    return await tools.general(ticker, query)


@node(name="news_agent")
async def news_agent(node_input: dict) -> dict:
    return await _section("news", node_input)


@node(name="financials_agent")
async def financials_agent(node_input: dict) -> dict:
    return await _section("financials", node_input)


@node(name="outlook_agent")
async def outlook_agent(node_input: dict) -> dict:
    return await _section("outlook", node_input)


@node(name="sector_agent")
async def sector_agent(node_input: dict) -> dict:
    return await _section("sector", node_input)


@node(name="general_agent")
async def general_agent(node_input: dict) -> dict:
    return await _section("general", node_input)


AGENT_NODES = {
    "news": news_agent,
    "financials": financials_agent,
    "outlook": outlook_agent,
    "sector": sector_agent,
    "general": general_agent,
}


async def _section(agent: str, node_input: dict) -> dict:
    try:
        raw = await _run_tool(agent, node_input)
    except Exception as exc:
        raw = f"{agent} failed: {type(exc).__name__}"
    return {
        "agent": agent,
        "probability": float(node_input.get("score") or 0),
        "raw": raw,
    }


@node(name="route")
async def route(ctx) -> dict:
    runtime = current_runtime()
    decision = await route_query(
        query=ctx.state.get("query") or "",
        ticker=ctx.state.get("ticker") or "",
        exchange=ctx.state.get("exchange") or "",
        settings=runtime.settings,
        classifier=runtime.classifier,
    )
    payload = decision.as_dict()
    ctx.state["routing"] = payload
    runtime.log.write(decision, runtime.settings.public_snapshot())
    return payload


@node(name="dispatch", rerun_on_resume=True)
async def dispatch(ctx) -> str:
    runtime = current_runtime()
    routing = ctx.state.get("routing") or {}
    selected = [name for name in routing.get("selected") or [] if name in AGENT_NODES]
    tool_plan = routing.get("tool_plan") or {}
    scores = routing.get("scores") or {}
    base = {
        "ticker": ctx.state.get("ticker") or "",
        "query": ctx.state.get("query") or "",
        "exchange": ctx.state.get("exchange") or "",
    }

    async def run_one(name: str) -> dict:
        payload = {
            **base,
            "score": float(scores.get(name) or 0),
            "tool_plan": list(tool_plan.get(name) or []),
        }
        return await ctx.run_node(
            AGENT_NODES[name],
            payload,
            use_sub_branch=True,
            run_id=name,
        )

    raw_sections = list(await asyncio.gather(*(run_one(name) for name in selected)))
    sections = bound_sections(
        [section for section in raw_sections if isinstance(section, dict)],
        runtime.settings.evidence_chars,
        runtime.settings.total_evidence_chars,
    )
    draft = render_report(
        ticker=base["ticker"],
        query=base["query"],
        exchange=base["exchange"],
        sections=sections,
        advice=bool(routing.get("advice_seeking")),
    )
    report = draft
    writer = getattr(runtime, "report_agent", None)
    if writer is not None:
        # One shared writer, not one model per specialist. A failure keeps the draft.
        try:
            rewritten = await ctx.run_node(
                writer,
                draft,
                use_sub_branch=True,
                run_id="report_writer",
            )
            text = _as_text(rewritten)
            if text.strip():
                report = text.strip()
        except Exception:
            report = draft
    ctx.state["sections"] = sections
    ctx.state["report"] = report
    return report


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("report", "text", "llm_report"):
            item = value.get(key)
            if isinstance(item, str):
                return item
    return ""


def build_workflow() -> Workflow:
    return Workflow(
        name="research",
        description="Route a finance question, fan out, and write a bounded note.",
        edges=[
            (START, route),
            (route, dispatch),
        ],
        max_concurrency=1,
    )
