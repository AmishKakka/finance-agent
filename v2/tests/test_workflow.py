import asyncio

from google.adk.workflow import node

from finance_v2.agents.report_agent import REPORT_INSTRUCTION, build_report_agent
from finance_v2.agents.tools import OfflineToolset
from finance_v2.config import Settings
from finance_v2.service import ResearchService
from finance_v2.tracking import DecisionLog


class RecordingToolset(OfflineToolset):
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def news(self, ticker: str, query: str) -> str:
        self.calls.append("news")
        return await super().news(ticker, query)

    async def financials(self, ticker: str, query: str, include_edgar: bool) -> str:
        self.calls.append("financials")
        return await super().financials(ticker, query, include_edgar)

    async def outlook(self, ticker: str, query: str) -> str:
        self.calls.append("outlook")
        return await super().outlook(ticker, query)

    async def sector(self, ticker: str, query: str) -> str:
        self.calls.append("sector")
        return await super().sector(ticker, query)

    async def general(self, ticker: str, query: str) -> str:
        self.calls.append("general")
        return await super().general(ticker, query)


def test_report_writer_is_one_llm_agent():
    agent = build_report_agent("gemini-2.5-flash")
    assert agent.name == "report_writer"
    assert "Do not invent" in REPORT_INSTRUCTION
    assert agent.output_key == "llm_report"


def test_workflow_runs_only_the_selected_specialist():
    tools = RecordingToolset()
    service = ResearchService(Settings(), toolset=tools, log=DecisionLog())

    async def run():
        quarter = await service.research("AAPL", "2025 Q2 results", "NASDAQ")
        missing = await service.research("", "balance sheet and cash flow", "")
        return quarter, missing

    quarter, missing = asyncio.run(run())
    assert quarter.decision.selected == ["financials"]
    assert "AAPL" in quarter.report
    assert "buy, sell, or hold" not in quarter.report
    assert tools.calls[0] == "financials"
    assert "outlook" not in tools.calls
    assert missing.decision.fallback is True
    assert missing.decision.selected == ["general"]
    assert tools.calls[-1] == "general"
    assert service.log.records


def test_optional_writer_replaces_the_draft():
    @node(name="fake_writer")
    async def fake_writer(node_input: str) -> str:
        assert "AAPL" in node_input
        return "MODEL NOTE for AAPL"

    tools = RecordingToolset()
    service = ResearchService(Settings(), toolset=tools, log=DecisionLog())
    service.report_agent = fake_writer
    result = asyncio.run(service.research("AAPL", "2025 Q2 results", "NASDAQ"))
    assert result.report == "MODEL NOTE for AAPL"
