"""The one report-writer agent.

Specialists are function nodes with tools, not LlmAgents. Giving each of them
a model would duplicate the client v1 already managed to share. When a Gemini
key is present, dispatch can hand the bounded evidence to this single agent.
"""

from __future__ import annotations

REPORT_INSTRUCTION = """You are a senior equity research analyst.
Write a short research note that answers the user.
Use only the evidence in the message. Do not invent figures, fiscal periods, or filings.
If a figure is missing, say so in one sentence.
If the user asks whether to buy, sell, or hold, refuse the recommendation and answer the factual question instead.
End with one sentence that the note is educational research and not investment advice.
"""


def build_report_agent(model: str):
    """Build the shared report writer. Importing ADK is local to this call."""
    from google.adk.agents import LlmAgent

    return LlmAgent(
        name="report_writer",
        model=model,
        description="Writes the research note from specialist evidence.",
        instruction=REPORT_INSTRUCTION,
        output_key="llm_report",
    )
