import json
import math
import operator
from langgraph.config import get_stream_writer
from langgraph.types import Send
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from typing import Any, DefaultDict, List, TypedDict, Annotated
from langchain_typesafe import Noul, TypeSafeClassifier
import os
from datetime import datetime
from tavily import TavilyClient
import numpy as np
import yfinance as yf
from rich.console import Console
from rich.markdown import Markdown
from dotenv import load_dotenv
from pydantic import BaseModel
import logging
from sec_edgar import edgar_groups, fetch_statement_facts, statement_freq
load_dotenv()
print("Import successfull!!!")

AGENT_NAMES = {
    "need_news": "NewsAgent",
    "need_fin_stmt": "FinancialStmtAgent",
    "need_outlook": "OutlookAgent",
    "need_sector": "SectorAgent",
    "need_general": "GeneralAgent",
}
ROUTING_THRESHOLD = 0.53
TOOL_THRESHOLD = 0.65
PROFILE_FIELDS = (
    "longName",
    "sector",
    "industry",
    "website",
    "country",
    "city",
    "state",
    "fullTimeEmployees",
    "longBusinessSummary",
)


def extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(extract_text_content(block) for block in content)
    if isinstance(content, dict):
        text = content.get("text")
        return text if isinstance(text, str) else ""
    return ""


def emit(payload: dict[str, Any]) -> None:
    """Push a progress event to the active graph stream. No-op outside a run."""
    try:
        get_stream_writer()(payload)
    except Exception:
        logging.debug("Progress event was not streamed", exc_info=True)


def sanitize(value: Any) -> Any:
    """Make tool payloads safe to embed in a JSON event."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, np.generic):
        return sanitize(value.item())
    if isinstance(value, dict):
        return {str(key): sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            return sanitize(to_dict())
        except Exception:
            return str(value)
    return str(value)


def format_tool_result(value: Any) -> str:
    if isinstance(value, str):
        return value
    to_string = getattr(value, "to_string", None)
    if callable(to_string) and not isinstance(value, dict):
        try:
            return to_string() # pyright: ignore[reportReturnType]
        except Exception:
            pass
    try:
        return json.dumps(sanitize(value), indent=2, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


STATEMENT_FREQ_METHODS = {
    "get_income_stmt",
    "get_balance_sheet",
    "get_cashflow",
    "get_earnings",
}


def route_agents(agents_prob: dict) -> tuple[list[str], list[dict], bool]:
    """Pick specialists by score. SEC facts are fetched inside FinancialStmtAgent."""
    probabilities = []
    agents_needed = []
    for name, prob in agents_prob.items():
        agent_name = AGENT_NAMES.get(name)
        if agent_name is None:
            continue
        score = float(prob)
        selected = score >= ROUTING_THRESHOLD
        if selected:
            agents_needed.append(agent_name)
        probabilities.append({
            "agent": agent_name,
            "score": score,
            "selected": selected,
        })

    used_fallback = False
    if not agents_needed:
        used_fallback = True
        agents_needed.append("GeneralAgent")
        marked = False
        for row in probabilities:
            if row["agent"] == "GeneralAgent":
                row["selected"] = True
                row["fallback"] = True
                marked = True
        if not marked:
            probabilities.append({
                "agent": "GeneralAgent",
                "score": 0.0,
                "selected": True,
                "fallback": True,
            })
        if "need_general" not in agents_prob:
            agents_prob["need_general"] = 0.0
    return agents_needed, probabilities, used_fallback


def tavily_results(response: Any) -> list[dict[str, Any]]:
    results = response.get("results", []) if isinstance(response, dict) else []
    cleaned = []
    for item in results:
        if not isinstance(item, dict):
            continue
        cleaned.append({
            "title": item.get("title"),
            "url": item.get("url"),
            "content": item.get("content"),
            "score": item.get("score"),
            "published_date": item.get("published_date"),
        })
    return sanitize(cleaned)


# Declaring schema for sections of the report 
class Section(BaseModel):
    name: str
    description: str

class Sections(BaseModel):
    sections: List[Section]

class Plan(BaseModel):
    agentsNeeded: List[str]
    subTasks: DefaultDict[str, str]

# Declaring state schema for the nodes
class State(TypedDict):
    tickerName: str
    query: str
    agentsProb: DefaultDict[str, float]
    agentsNeeded: List[str]
    completedSections: Annotated[List[dict[str, Any]], operator.add]
    finalReport: str


class Agents:
    def __init__(self):
        gemini_key = os.getenv("GEMINI_API_KEY") or ""
        jev_key = os.getenv("JEV_API_KEY") or ""
        tavily_key = os.getenv("TAVILY_API_KEY") or ""
        self.llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", api_key=gemini_key)
        self.tavily = TavilyClient(tavily_key)
        self.supervisor = TypeSafeClassifier(api_key=jev_key)

    def Supervisor(self, state: State):
        emit({
            "type": "trace",
            "agent": "supervisor",
            "status": "started",
            "message": f"Scoring specialized agents for {state['tickerName'] or 'the query'}.",
        })
        response = self.supervisor.invoke(
            {
                "state": f"""
                    Ticker: {state["tickerName"]}
                    User query: {state["query"]}

                    Available specialized agents:
                    - NewsAgent: recent news and event summaries
                    - FinancialStmtAgent: income statement, balance sheet, cash flow, earnings, and SEC filing figures such as a 10-Q or 10-K
                    - OutlookAgent: analyst recommendations, price targets, revenue/growth estimates
                    - SectorAgent: sector/industry outlook and news
                    - GeneralAgent: vague or broad questions, including what the company does
                    """,
                "questions": {
                    "need_news": Noul(
                        instructions="Does this query require recent news, events, or product announcements about the company?",
                        criteria={
                            "true": "The query asks about latest developments, news, or current events.",
                            "false": "The query is only about financial statements, analyst outlook, or sector trends."
                        } # type: ignore[reportArgumentType]
                    ),
                    "need_fin_stmt": Noul(
                        instructions="Does this query require the company's financial statements or SEC filing figures (income statement, balance sheet, cash flow, earnings, 10-Q, or 10-K)?",
                        criteria={
                            "true": "The query asks about revenue, profit, earnings, margins, cash flow, the balance sheet, quarterly or annual results, or a 10-Q or 10-K.",
                            "false": "The query does not need statement figures or an SEC filing."
                        } # type: ignore[reportArgumentType]
                    ),
                    "need_outlook": Noul(
                        instructions="Does this query require analyst recommendations, price targets, revenue estimates, or growth outlook?",
                        criteria={
                            "true": "The query asks about future expectations, analyst views, or price targets.",
                            "false": "The query is only about historical statements or current news."
                        } # type: ignore[reportArgumentType]
                    ),
                    "need_sector": Noul(
                        instructions="Does this query require sector or industry-level outlook and news (not company-specific)?",
                        criteria={
                            "true": "The query is about the broader industry, sector trends, or competitive landscape.",
                            "false": "The query is focused on one specific company."
                        } # type: ignore[reportArgumentType]
                    ),
                    "need_general": Noul(
                        instructions="Is this a vague, broad, or overview question about the company, including what the company does?",
                        criteria={
                            "true": "The query is vague or general, such as what the company does, what it is, an overview, or a plain explanation. Examples: 'what it does?', 'tell me about this company'.",
                            "false": "The query specifically asks for news, financial statements, analyst outlook, sector trends, or SEC filings."
                        } # type: ignore[reportArgumentType]
                    )
                }
            }
        )
        logging.info("Supervisor Node results: ", response)
        agents_prob = {
            name: noulResponse.noul for name, noulResponse in response.nouls.items()
        }
        agents_needed, probabilities, used_fallback = route_agents(agents_prob)
        if used_fallback:
            decision = "No specialist cleared the threshold. GeneralAgent will answer."
            completed = "No specialist cleared the threshold. Selected GeneralAgent."
        else:
            decision = "Agent scores are in."
            completed = "Selected " + ", ".join(agents_needed) + "."
        emit({
            "type": "trace",
            "agent": "supervisor",
            "status": "decision",
            "message": decision,
            "threshold": ROUTING_THRESHOLD,
            "probabilities": probabilities,
            "selected": agents_needed,
            "fallback": used_fallback,
        })
        emit({
            "type": "trace",
            "agent": "supervisor",
            "status": "completed",
            "message": completed,
        })
        return {
            "agentsProb": agents_prob,
            "agentsNeeded": agents_needed
        }

    def assignAgents(self, state: State):
        return [Send(agent_name, state) for agent_name in state["agentsNeeded"]]

    def NewsAgent(self, state: State):
        '''
            Get the recent news based on the query or company name.
        '''
        request = {
            "query": state["query"],
            "topic": "news",
            "search_depth": "fast",
            "max_results": 6,
            "time_range": "month",
        }
        emit({
            "type": "trace",
            "agent": "NewsAgent",
            "status": "started",
            "message": "Fetching recent company news.",
        })
        emit({
            "type": "trace",
            "agent": "NewsAgent",
            "status": "request",
            "message": "Calling Tavily search.",
            "request": request,
        })
        try:
            raw_news = ""
            response = self.tavily.search(**request)
            results = response["results"] if isinstance(response, dict) else []
            for r in results:
                raw_news += "\n".join(f"Score:{r["score"]} /t{r["title"]}: {r["content"]}/t Published on:{r["published_date"]}")
            emit({
                "type": "trace",
                "agent": "NewsAgent",
                "status": "response",
                "title": "Tavily response",
                "source": "tavily",
                "results": tavily_results(response),
            })
            emit({
                "type": "trace",
                "agent": "NewsAgent",
                "status": "completed",
                "message": f"Tavily returned {len(results)} result{'s' if len(results) != 1 else ''}.",
            })
            return { 
                "completedSections": [{
                    "agent": "NewsAgent",
                    "probability": state["agentsProb"]["need_news"],
                    "raw": raw_news,
                }] 
            }
        except Exception as exc:
            emit({
                "type": "trace",
                "agent": "NewsAgent",
                "status": "error",
                "message": f"Tavily request failed: {type(exc).__name__}: {exc}",
            })
            return {
                "completedSections": [{
                    "agent": "NewsAgent",
                    "probability": state["agentsProb"]["need_news"],
                    "raw": "No recent news found",
                }]
            }

    def FinancialStmtAgent(self, state: State):
        '''
            Pulls cash flow, earnings, income statements, ratios from yfinance API.
        '''
        # exiting early if company name is not provided
        if state["tickerName"] == "":
            emit({
                "type": "trace",
                "agent": "FinancialStmtAgent",
                "status": "error",
                "message": "No ticker was provided, so no statements were fetched.",
            })
            return {
                "completedSections": [{
                    "agent": "OutlookAgent",
                    "probability": state["agentsProb"]["need_outlook"],
                    "raw": "No outlook around this company found",
                }]
            }
        emit({
            "type": "trace",
            "agent": "FinancialStmtAgent",
            "status": "started",
            "message": f"Deciding which yfinance statements to pull for {state['tickerName']}.",
        })
        resp = self.supervisor.invoke({
                "state": f"""Ticker: {state['tickerName']}
                    User query: {state['query']}
                    We are deciding which financial statement data to fetch for this company.""",
                "questions": {
                    "get_income_stmt": Noul(
                        instructions="Does the user query require the income statement (revenue, net income, profitability, margins, operating expenses)?",
                        criteria={
                            "true": "The query asks about earnings, profit, revenue, net income, margins, or overall profitability.",
                            "false": "The query is only about balance sheet items, cash flow, or does not need income statement data."
                        } # type: ignore[reportArgumentType]
                    ),
                    "get_balance_sheet": Noul(
                        instructions="Does the user query require the balance sheet (assets, liabilities, equity, cash position, debt)?",
                        criteria={
                            "true": "The query asks about cash position, debt, assets, liabilities, equity, or overall financial health / solvency.",
                            "false": "The query is only about earnings, cash flow from operations, or does not need balance sheet data."
                        } # type: ignore[reportArgumentType]
                    ),
                    "get_cashflow": Noul(
                        instructions="Does the user query require the cash flow statement (operating, investing, financing cash flow, free cash flow)?",
                        criteria={
                            "true": "The query asks whether the company is cash-flow positive, free cash flow, cash generation, or cash burn.",
                            "false": "The query is only about income statement profitability or balance sheet items and does not need cash flow data."
                        } # type: ignore[reportArgumentType]
                    ),
                    "get_earnings_dates": Noul(
                        instructions="Does the user query require upcoming or past earnings dates / earnings calendar?",
                        criteria={
                            "true": "The query explicitly asks about next earnings date, earnings calendar, or when results will be released.",
                            "false": "The query does not ask about earnings timing or calendar."
                        } # type: ignore[reportArgumentType]
                    )
                }
            })
        calls = []
        freq = statement_freq(state["query"])
        for function_name, noulResponse in resp.nouls.items():
            score = float(noulResponse.noul)
            calls.append({
                "name": function_name,
                "score": score,
                "selected": score >= TOOL_THRESHOLD,
            })
        emit({
            "type": "trace",
            "agent": "FinancialStmtAgent",
            "status": "decision",
            "message": f"Statement calls scored. Frequency: {freq}.",
            "threshold": TOOL_THRESHOLD,
            "calls": calls,
        })
        finStmt_data = {}
        try:
            ticker = yf.Ticker(state["tickerName"])
            for call in calls:
                function_name = call["name"]
                # Lowered the Noul confidence, becuase sometimes for some stocks it works at 0.85 and not for others
                if not call["selected"]:
                    continue
                arguments = {"as_dict": True}
                if function_name in STATEMENT_FREQ_METHODS:
                    arguments["freq"] = freq # pyright: ignore[reportArgumentType]
                emit({
                    "type": "trace",
                    "agent": "FinancialStmtAgent",
                    "status": "request",
                    "message": f"Calling yfinance Ticker.{function_name}({', '.join(f'{key}={value}' for key, value in arguments.items())}).",
                    "request": {
                        "ticker": state["tickerName"],
                        "method": function_name,
                        "arguments": arguments,
                    },
                })
                if hasattr(ticker, function_name):
                    method_to_call = getattr(ticker, function_name)
                    result = method_to_call(**arguments)
                    finStmt_data[function_name] = str(result)
                    body = format_tool_result(result)
                else:
                    body = f"Method {function_name} not found for {state['tickerName']}"
                    finStmt_data[function_name] = body
                emit({
                    "type": "trace",
                    "agent": "FinancialStmtAgent",
                    "status": "response",
                    "title": f"yfinance {function_name}",
                    "source": "yfinance",
                    "body": body,
                })
            yfinance_note = ""
        except Exception as exc:
            yfinance_note = f"yfinance request failed: {type(exc).__name__}: {exc}"
            emit({
                "type": "trace",
                "agent": "FinancialStmtAgent",
                "status": "response",
                "title": "yfinance statements",
                "source": "yfinance",
                "body": yfinance_note,
            })

        selected_calls = [call["name"] for call in calls if call["selected"]]
        groups = edgar_groups(state["query"], selected_calls)
        edgar_text = ""
        edgar_matched = False
        if groups:
            emit({
                "type": "trace",
                "agent": "FinancialStmtAgent",
                "status": "request",
                "message": "Calling SEC EDGAR for the statement lines this query needs.",
                "request": {
                    "ticker": state["tickerName"],
                    "source": "SEC EDGAR companyfacts",
                    "groups": groups,
                },
            })
            try:
                edgar = fetch_statement_facts(state["tickerName"], state["query"], groups)
                edgar_text = edgar.get("facts_text") or ""
                edgar_matched = bool(edgar.get("matched"))
                cache_note = " Cached companyfacts." if edgar.get("cached") else ""
                emit({
                    "type": "trace",
                    "agent": "FinancialStmtAgent",
                    "status": "response",
                    "title": "SEC EDGAR facts",
                    "source": "edgar",
                    "body": edgar_text or edgar.get("error") or "No EDGAR facts for the selected lines.",
                })
                if edgar.get("filings"):
                    emit({
                        "type": "trace",
                        "agent": "FinancialStmtAgent",
                        "status": "response",
                        "title": "SEC EDGAR filings",
                        "source": "sec",
                        "filings": edgar["filings"],
                    })
                if edgar.get("error") and not edgar_matched:
                    yfinance_note = yfinance_note or edgar["error"]
                edgar_cache_note = cache_note
            except Exception as exc:
                edgar_cache_note = ""
                emit({
                    "type": "trace",
                    "agent": "FinancialStmtAgent",
                    "status": "response",
                    "title": "SEC EDGAR facts",
                    "source": "edgar",
                    "body": f"EDGAR request failed: {type(exc).__name__}: {exc}",
                })
        else:
            edgar_cache_note = ""

        if not finStmt_data and not edgar_text:
            emit({
                "type": "trace",
                "agent": "FinancialStmtAgent",
                "status": "error",
                "message": yfinance_note or "No statement data was fetched.",
            })
            return {
                "completedSections": [{
                    "agent": "FinancialStmtAgent",
                    "probability": state["agentsProb"]["need_fin_stmt"],
                    "raw": "No financial data found",
                }]
            }

        parts = []
        if finStmt_data:
            parts.append(
                f"Statement frequency: {freq}. Column dates are period ends. "
                "A fiscal quarter is the company's quarter, not necessarily the calendar quarter.\n"
                f"{finStmt_data}"
            )
        if edgar_text:
            parts.append(edgar_text)
        fetched = list(finStmt_data)
        if edgar_matched:
            fetched.append("EDGAR")
        emit({
            "type": "trace",
            "agent": "FinancialStmtAgent",
            "status": "completed",
            "message": (
                "Fetched " + ", ".join(fetched) + "." + edgar_cache_note
                if fetched
                else "No statement call cleared the threshold."
            ),
        })
        probability = state["agentsProb"]["need_fin_stmt"]
        if edgar_matched:
            probability = max(probability, 1.0)
        return {
            "completedSections": [{
                "agent": "FinancialStmtAgent",
                "probability": probability,
                "raw": "\n\n".join(parts),
            }]
        }

    def OutlookAgent(self, state: State):
        '''
            Retrieves price targets, revenue estimates, analyst recommendations from yfinance and generates insights.
        '''
        if state["tickerName"] == "":
            emit({
                "type": "trace",
                "agent": "OutlookAgent",
                "status": "error",
                "message": "No ticker was provided, so no outlook data was fetched.",
            })
            return {
                "completedSections": [{
                    "agent": "OutlookAgent",
                    "probability": state["agentsProb"]["need_outlook"],
                    "raw": "No outlook around this company found",
                }]
            }
        emit({
            "type": "trace",
            "agent": "OutlookAgent",
            "status": "started",
            "message": f"Deciding which yfinance outlook calls to make for {state['tickerName']}.",
        })
        try:
            ticker = yf.Ticker(state["tickerName"])
            outlook_data = {}
            resp = self.supervisor.invoke({
                "state": f"""Ticker: {state['tickerName']}
                        User query: {state['query']}
                        We are deciding which analyst outlook data to fetch for this company.""",
                "questions": {
                    "get_recommendations_summary": Noul(
                        instructions="Does the user query require analyst recommendations or consensus rating (buy/hold/sell)?",
                        criteria={
                            "true": "The query asks about analyst ratings, recommendations, consensus, or what analysts think of the stock.",
                            "false": "The query is only about price targets, revenue estimates, or growth numbers and does not need the recommendation summary."
                        } # type: ignore[reportArgumentType]
                    ),
                    "get_analyst_price_targets": Noul(
                        instructions="Does the user query require analyst price targets (mean, high, low target price)?",
                        criteria={
                            "true": "The query asks about price target, target price, upside, or what price analysts expect.",
                            "false": "The query does not ask about target prices."
                        } # type: ignore[reportArgumentType]
                    ),
                    "get_revenue_estimate": Noul(
                        instructions="Does the user query require revenue estimates or sales forecasts?",
                        criteria={
                            "true": "The query asks about expected revenue, sales forecasts, or top-line estimates.",
                            "false": "The query does not ask about revenue or sales estimates."
                        } # type: ignore[reportArgumentType]
                    ),
                    "get_growth_estimates": Noul(
                        instructions="Does the user query require growth estimates (EPS growth, revenue growth, long-term growth)?",
                        criteria={
                            "true": "The query asks about growth rates, expected growth, EPS growth, or future expansion.",
                            "false": "The query does not ask about growth estimates."
                        } # type: ignore[reportArgumentType]
                    ),
                }
            })
            calls = []
            for function_name, noulResponse in resp.nouls.items():
                score = float(noulResponse.noul)
                calls.append({
                    "name": function_name,
                    "score": score,
                    "selected": score >= TOOL_THRESHOLD,
                })
            emit({
                "type": "trace",
                "agent": "OutlookAgent",
                "status": "decision",
                "message": "Outlook calls scored.",
                "threshold": TOOL_THRESHOLD,
                "calls": calls,
            })
            for call in calls:
                function_name = call["name"]
                if not call["selected"]:
                    continue
                emit({
                    "type": "trace",
                    "agent": "OutlookAgent",
                    "status": "request",
                    "message": f"Calling yfinance Ticker.{function_name}().",
                    "request": {
                        "ticker": state["tickerName"],
                        "method": function_name,
                        "arguments": {},
                    },
                })
                if hasattr(ticker, function_name):
                    method_to_call = getattr(ticker, function_name)
                    result = method_to_call()
                    outlook_data[function_name] = str(result)
                    body = format_tool_result(result)
                else:
                    body = f"Method {function_name} not found for {state['tickerName']}"
                    outlook_data[function_name] = body
                emit({
                    "type": "trace",
                    "agent": "OutlookAgent",
                    "status": "response",
                    "title": f"yfinance {function_name}",
                    "source": "yfinance",
                    "body": body,
                })
            emit({
                "type": "trace",
                "agent": "OutlookAgent",
                "status": "completed",
                "message": (
                    "Fetched " + ", ".join(outlook_data) + "."
                    if outlook_data
                    else "No outlook call cleared the threshold."
                ),
            })
            return { 
                "completedSections": [{
                    "agent": "OutlookAgent",
                    "probability": state["agentsProb"]["need_outlook"],
                    "raw": outlook_data,
                }] 
            }
        except Exception as exc:
            emit({
                "type": "trace",
                "agent": "OutlookAgent",
                "status": "error",
                "message": f"yfinance request failed: {type(exc).__name__}: {exc}",
            })
            return {
                "completedSections": [{
                    "agent": "OutlookAgent",
                    "probability": state["agentsProb"]["need_outlook"],
                    "raw": "No outlook around this company found",
                }]
            }
    
    def SectorAgent(self, state: State):
        '''
            Get the recent news around a Sector/Industry.
        '''
        request = {
            "query": state["query"],
            "topic": "news",
            "search_depth": "fast",
            "max_results": 6,
            "time_range": "month",
        }
        emit({
            "type": "trace",
            "agent": "SectorAgent",
            "status": "started",
            "message": "Fetching sector and industry news.",
        })
        emit({
            "type": "trace",
            "agent": "SectorAgent",
            "status": "request",
            "message": "Calling Tavily search.",
            "request": request,
        })
        try: 
            raw_news = ""
            response = self.tavily.search(**request)
            results = response["results"] if isinstance(response, dict) else []
            for r in results:
                raw_news += "\n".join(f"Score:{r["score"]} /t{r["title"]}: {r["content"]}/t Published on: {r["published_date"]}")
            emit({
                "type": "trace",
                "agent": "SectorAgent",
                "status": "response",
                "title": "Tavily response",
                "source": "tavily",
                "results": tavily_results(response),
            })
            emit({
                "type": "trace",
                "agent": "SectorAgent",
                "status": "completed",
                "message": f"Tavily returned {len(results)} result{'s' if len(results) != 1 else ''}.",
            })
            return { 
                "completedSections": [{
                    "agent": "SectorAgent",
                    "probability": state["agentsProb"]["need_sector"],
                    "raw": raw_news,
                }] 
            }
        except Exception as exc:
            emit({
                "type": "trace",
                "agent": "SectorAgent",
                "status": "error",
                "message": f"Tavily request failed: {type(exc).__name__}: {exc}",
            })
            return {
                "completedSections": [{
                    "agent": "SectorAgent",
                    "probability": state["agentsProb"]["need_sector"],
                    "raw": "No outlook around this sector found",
                }]
            }

    def GeneralAgent(self, state: State):
        '''
            Answer vague or broad questions, such as what the company does.
        '''
        emit({
            "type": "trace",
            "agent": "GeneralAgent",
            "status": "started",
            "message": f"Answering a general question about {state['tickerName']}.",
        })
        profile = {}
        profile_error = ""
        emit({
            "type": "trace",
            "agent": "GeneralAgent",
            "status": "request",
            "message": "Calling yfinance Ticker.info for the company profile.",
            "request": {
                "ticker": state["tickerName"],
                "method": "info",
                "fields": list(PROFILE_FIELDS),
            },
        })
        try:
            info = yf.Ticker(state["tickerName"]).info or {}
            profile = {
                field: info.get(field)
                for field in PROFILE_FIELDS
                if info.get(field) not in (None, "")
            }
            emit({
                "type": "trace",
                "agent": "GeneralAgent",
                "status": "response",
                "title": "yfinance company profile",
                "source": "yfinance",
                "body": format_tool_result(profile) if profile else "No company profile fields were returned.",
            })
        except Exception as exc:
            profile_error = f"{type(exc).__name__}: {exc}"
            emit({
                "type": "trace",
                "agent": "GeneralAgent",
                "status": "response",
                "title": "yfinance company profile",
                "source": "yfinance",
                "body": f"Profile request failed: {profile_error}",
            })

        company = profile.get("longName") or state["tickerName"]
        request = {
            "query": f"What does {company} ({state['tickerName']}) do? {state['query']}",
            "topic": "general",
            "search_depth": "fast",
            "max_results": 5,
        }
        search_error = ""
        results = []
        emit({
            "type": "trace",
            "agent": "GeneralAgent",
            "status": "request",
            "message": "Calling Tavily for a plain-language description.",
            "request": request,
        })
        try:
            response = self.tavily.search(**request)
            results = tavily_results(response)
            emit({
                "type": "trace",
                "agent": "GeneralAgent",
                "status": "response",
                "title": "Tavily response",
                "source": "tavily",
                "results": results,
            })
        except Exception as exc:
            search_error = f"{type(exc).__name__}: {exc}"
            emit({
                "type": "trace",
                "agent": "GeneralAgent",
                "status": "response",
                "title": "Tavily response",
                "source": "yfinance",
                "body": f"Tavily request failed: {search_error}",
            })

        raw_parts = []
        if profile:
            raw_parts.append("Company profile\n" + "\n".join(
                f"{key}: {value}" for key, value in profile.items()
            ))
        if results:
            raw_parts.append("\n".join(
                f"{item.get('title')}: {item.get('content')}" for item in results
            ))
        if not raw_parts:
            raw_parts.append("No general company description found")
        emit({
            "type": "trace",
            "agent": "GeneralAgent",
            "status": "completed",
            "message": (
                f"Profile fields: {len(profile)}. Tavily results: {len(results)}."
            ),
        })
        return {
            "completedSections": [{
                "agent": "GeneralAgent",
                "probability": state["agentsProb"].get("need_general", 0),
                "raw": "\n\n".join(raw_parts),
            }]
        }

    def Controller(self, state: State):
        '''
            Get the inputs from all the agents to generate the report.
        '''
        sections = sorted(
            state["completedSections"],
            key=lambda s: s.get("probability", 0),
            reverse=True
        )

        evidence = "\n\n".join(
            f"### {s['agent']} (relevance: {s['probability']:.2f})\n{s['raw']}" for s in sections
        )
        logging.info("Evidence found: %s", evidence)
        emit({
            "type": "trace",
            "agent": "controller",
            "status": "started",
            "message": "Summarizing the agent evidence into the research report.",
            "sections": [
                {
                    "agent": section.get("agent"),
                    "probability": float(section.get("probability", 0) or 0),
                }
                for section in sections
            ],
        })

        report_chunks = []
        for chunk in self.llm.stream([
            SystemMessage(content=f"""You are a senior equity research analyst.
                Write a clear, professional investment research note that answers the user's question.
                Use only the evidence below. Do not invent figures, fiscal years, or filing contents.
                Give more weight to higher-relevance sections.

                If the user names a quarter or year, answer that period.
                Prefer SEC EDGAR facts labeled with that fiscal year and quarter over annual statement columns.
                A fiscal quarter is the company's quarter. State the period-end date from the evidence.
                Do not replace a requested quarter with a full-year table or a later fiscal year.
                Keep year-to-date totals in a separate sentence from the three-month quarter.
                Do not say a quarter is missing when the evidence includes it.
                If a figure is not in the evidence, say so in one sentence. Do not tell the reader to look up a filing that is not in the evidence.

                Today's date: {datetime.now()}
                If the evidence is older than today, say so in one sentence, then answer from that evidence.

                Format the report in clean GitHub-Flavored Markdown:
                - Start with a clear title (#) and a concise executive summary paragraph.
                - Organize sections with clear headings (## and ###).
                - Use Markdown tables whenever presenting financial statement metrics, period-over-period comparisons, analyst price targets, or consensus estimates.
                - Use bullet points for key takeaways, recent catalysts, and risks, and short paragraphs for narrative explanation.
                - Use **bold** sparingly for key figures and labels."""),
            HumanMessage(content=f"""Ticker: {state['tickerName'] or 'not specified'}
                User question: {state['query']}

                Evidence from specialized agents:
                {evidence}

                Produce the final research report.
            """)
        ]):
            text = extract_text_content(chunk.content)
            if text:
                report_chunks.append(text)
        logging.info("chunks: %s", report_chunks)
        final_report = "".join(report_chunks)
        if not final_report.strip():
            emit({
                "type": "trace",
                "agent": "controller",
                "status": "error",
                "message": "The report model returned no text.",
            })
            raise RuntimeError("The report model returned no text.")
        emit({
            "type": "trace",
            "agent": "controller",
            "status": "completed",
            "message": "Report written. The note is in the chat.",
        })
        return {"finalReport": final_report}
    
    def buildGraph(self):
        '''
        Build the entire workflow.
        Adding Nodes and conditional edges to activate only required Agents.
        '''
        orchestrator = StateGraph(State)
        # Adding agents as Nodes to the graph
        orchestrator.add_node("supervisor", self.Supervisor)
        orchestrator.add_node("NewsAgent", self.NewsAgent)
        orchestrator.add_node("FinancialStmtAgent", self.FinancialStmtAgent)
        orchestrator.add_node("OutlookAgent", self.OutlookAgent)
        orchestrator.add_node("SectorAgent", self.SectorAgent)
        orchestrator.add_node("GeneralAgent", self.GeneralAgent)
        orchestrator.add_node("controller", self.Controller)

        # Adding edges between nodes as Path in the graph
        orchestrator.add_edge(START, "supervisor")
        orchestrator.add_conditional_edges("supervisor", 
                                            self.assignAgents, 
                                            ["NewsAgent", "FinancialStmtAgent", "OutlookAgent", "SectorAgent", "GeneralAgent"])
        orchestrator.add_edge("NewsAgent", "controller")
        orchestrator.add_edge("FinancialStmtAgent", "controller")
        orchestrator.add_edge("OutlookAgent", "controller")
        orchestrator.add_edge("SectorAgent", "controller")
        orchestrator.add_edge("GeneralAgent", "controller")
        orchestrator.add_edge("controller", END)
        return orchestrator.compile()
 