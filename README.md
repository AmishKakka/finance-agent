# Agent Warren: Multi-Agent Research System with LangGraph

Takes a user query, with an optional company ticker, and writes an investment research note. A supervisor routes the query to specialized agents. The left side of the page is the chat. The right side is a read-only log of each agent’s tool calls.

## How it works

1. **Supervisor (Jev)** scores each agent. Agents at or above 0.53 run. If none clear that bar, **GeneralAgent** answers.
2. **Selected agents run in parallel** (LangGraph).
3. **Controller** calls Gemini once and writes the note from the evidence those agents returned.

A ticker is optional. Sector or industry questions can run without one. When a ticker is entered, it must be in the NASDAQ or NYSE list in `ticker.csv`.

## Agents

| Agent | What it does |
|-------|--------------|
| **NewsAgent** | Recent news and events (Tavily) |
| **FinancialStmtAgent** | Income statement, balance sheet, cash flow, and earnings (yfinance). For statement questions it also reads SEC EDGAR company facts for the lines the query names, such as a fiscal quarter from a 10-Q. |
| **OutlookAgent** | Analyst recommendations, price targets, and revenue and growth estimates (yfinance) |
| **SectorAgent** | Sector and industry news (Tavily) |
| **GeneralAgent** | Vague questions, including what a company does (yfinance profile plus Tavily) |

Financial and outlook agents use Jev again to choose which yfinance calls to make. Those calls run only when the score is at least 0.65. A quarter in the query selects quarterly statements. Otherwise the statements are annual.

EDGAR is not called on every query. It runs inside **FinancialStmtAgent** when the query needs statement figures. Repeated reads for the same company reuse a short in-memory cache.

## Example

**Ticker:** `AAPL`

**Query:** `2025 Q2 results`

**Jev selects FinancialStmtAgent.** EDGAR supplies the three-month figures for fiscal Q2 2025 from the 10-Q, plus the same quarter a year earlier. The note answers that quarter instead of substituting a later full year.

**Routing:** TypeSafe Jev

**Orchestration:** LangGraph

**Report model:** Gemini 3.8 Flash

**Data:** SEC EDGAR company facts, yfinance, and Tavily

## Interface

- Example prompts are shown until the first query. **Clear Chat** restores them.
- The ticker field suggests symbols from `ticker.csv`.
- The process panel shows the supervisor scores and the raw tool responses.
- A finished report can be downloaded.

## Installation

```bash
git clone https://github.com/AmishKakka/finance-agent.git
cd finance-agent
python -m venv venv
source ./venv/bin/activate
pip install -r requirements.txt

# Add your keys to .env
GEMINI_API_KEY=...
JEV_API_KEY=...
TAVILY_API_KEY=...

# Create ticker.csv if it is not already present
python setup_data.py

# Run the application
uvicorn main:app --reload
# Then visit http://127.0.0.1:8000/
```

EDGAR does not need an API key. The Gemini, Jev, and Tavily keys used here are free-tier keys.
