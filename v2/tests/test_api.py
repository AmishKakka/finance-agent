import json

from fastapi.testclient import TestClient

from finance_v2.api.server import create_app
from finance_v2.config import Settings


def _client(**overrides) -> TestClient:
    settings = Settings(**overrides)
    return TestClient(create_app(settings))


def test_health_and_brief_contract():
    client = _client()
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["service"] == "finance-v2"
    assert health.json()["v1Footprint"]["aaplCompanyfactsBytes"] > 0

    missing = client.post("/api/brief", json={"ticker": "TCS"})
    assert missing.status_code == 400
    assert missing.json()["error"]["code"] == "INVALID_TICKER"

    first = client.post(
        "/api/brief",
        json={"ticker": "tcs", "exchange": "NSE", "companyName": "Tata Consultancy Services"},
    )
    assert first.status_code == 200
    body = first.json()
    assert body["ok"] is True
    data = body["data"]
    assert data["ticker"] == "TCS"
    assert data["exchange"] == "NSE"
    assert data["companyName"] == "Tata Consultancy Services"
    assert data["dataCompleteness"] == "PARTIAL_NO_FUNDAMENTALS"
    assert data["fundamentals"] is None
    assert data["cacheStatus"] == "MISS"
    assert "Not SEBI-registered investment advice" in data["baseReport"]["executiveSnapshot"]
    assert data["communityDebate"] == {"bullPoints": [], "bearPoints": []}

    second = client.post("/api/brief", json={"ticker": "TCS", "exchange": "NSE"})
    assert second.status_code == 200
    assert second.json()["data"]["cacheStatus"] == "HIT"
    assert second.json()["data"]["baseReport"]["executiveSnapshot"] == data["baseReport"]["executiveSnapshot"]


def test_followup_and_research_and_stream():
    client = _client()
    follow = client.post(
        "/api/followup",
        json={"ticker": "RELIANCE", "exchange": "NSE", "query": "BSE filings and catalysts"},
    )
    assert follow.status_code == 200
    payload = follow.json()["data"]
    assert payload["routing"]["route"] == "FILINGS_CATALYSTS"
    assert "news_filings" in payload["routing"]["selectedAgents"]
    assert "fundamentals" in payload["routing"]["selectedAgents"]
    assert payload["cloudAnswer"]
    assert "RELIANCE" in payload["contextMarkdown"]

    research = client.post(
        "/v2/research",
        json={"ticker": "AAPL", "query": "2025 Q2 results", "exchange": "NASDAQ"},
    )
    assert research.status_code == 200
    decision = research.json()["decision"]
    assert decision["selected"] == ["financials"]
    assert "edgar_facts" in decision["tool_plan"]["financials"]
    assert "data" not in research.json()

    with client.stream(
        "POST",
        "/v2/research/stream",
        json={"ticker": "AAPL", "query": "latest news on the company", "exchange": "NASDAQ"},
    ) as response:
        assert response.status_code == 200
        events = [json.loads(line) for line in response.iter_lines() if line]
    kinds = [event["type"] for event in events]
    assert "routing" in kinds
    assert "section" in kinds
    assert "token" in kinds
    assert "report" in kinds
    assert kinds[-1] == "done"
    routing = next(event for event in events if event["type"] == "routing")
    assert routing["decision"]["selected"] == ["news"]


def test_auth_and_rate_limit():
    client = _client(api_key="test-key", auth_mode="required", rate_limit_brief=2)
    denied = client.post("/api/brief", json={"ticker": "TCS", "exchange": "NSE"})
    assert denied.status_code == 401
    assert denied.json()["error"]["code"] == "UNAUTHORIZED"

    headers = {"Authorization": "Bearer test-key"}
    assert client.post("/api/brief", json={"ticker": "TCS", "exchange": "NSE"}, headers=headers).status_code == 200
    assert client.post("/api/brief", json={"ticker": "TCS", "exchange": "NSE"}, headers=headers).status_code == 200
    limited = client.post("/api/brief", json={"ticker": "INFY", "exchange": "NSE"}, headers=headers)
    assert limited.status_code == 429
    assert limited.json()["error"]["code"] == "RATE_LIMITED"
    assert limited.json()["error"]["retryAfterSec"] >= 1

    app_check = _client(api_key="test-key", require_app_check=True)
    blocked = app_check.post(
        "/api/brief",
        json={"ticker": "TCS", "exchange": "NSE"},
        headers={"Authorization": "Bearer test-key"},
    )
    assert blocked.status_code == 401
    allowed = app_check.post(
        "/api/brief",
        json={"ticker": "TCS", "exchange": "NSE"},
        headers={"Authorization": "Bearer test-key", "X-Firebase-AppCheck": "dev-token"},
    )
    assert allowed.status_code == 200
