import asyncio

from finance_v2.config import Settings
from finance_v2.eval.harness import evaluate
from finance_v2.routing.catalog import AGENTS
from finance_v2.routing.router import route_query
from finance_v2.routing.scorer import combine_score, cosine, hashed_vector
from finance_v2.tracking import DecisionLog


def test_embedding_confirms_only_inside_the_uncertain_band():
    settings = Settings()
    assert combine_score(0.8, 0.1, settings) == (0.8, "lexical")
    assert combine_score(0.1, 0.99, settings)[0] == 0.1
    below = combine_score(0.4, 0.2, settings)
    assert below == (0.4, "lexical")
    confirmed = combine_score(0.4, 0.9, settings)
    assert confirmed[1] == "embedding"
    assert confirmed[0] >= settings.select_threshold


def test_description_is_closer_to_itself_than_to_another_agent():
    news = hashed_vector(AGENTS["news"].description)
    sector = hashed_vector(AGENTS["sector"].description)
    assert cosine(news, news) > cosine(news, sector)


def test_checked_in_routing_cases_match():
    log = DecisionLog()
    summary = asyncio.run(evaluate(log=log))
    assert summary["failures"] == []
    assert summary["metrics"]["micro_f1"] == 1.0
    assert summary["metrics"]["exact_match"] == 1.0
    assert summary["records"] == summary["metrics"]["cases"]
    assert summary["experiment"] == "finance_v2_routing_eval"
    assert log.records[0]["experiment"] == "finance_v2_routing"
    assert "config" in log.records[0]
    assert "metrics" in log.records[0]


class _FakeClassifier:
    async def classify_agents(self, query: str, ticker: str) -> dict[str, float]:
        return {name: (0.91 if name == "news" else 0.05) for name in AGENTS}


def test_llm_fallback_runs_only_in_the_uncertain_band():
    settings = Settings()

    async def run():
        # "latest" is a weak news cue inside [uncertain_low, select_threshold).
        band = Settings(embedding_confirm_min=0.99)
        uncertain = await route_query("latest", ticker="TCS", settings=band)
        rescued = await route_query(
            "latest",
            ticker="TCS",
            settings=band,
            classifier=_FakeClassifier(),
        )
        confident = await route_query(
            "2025 Q2 results",
            ticker="AAPL",
            settings=settings,
            classifier=_FakeClassifier(),
        )
        return uncertain, rescued, confident

    uncertain, rescued, confident = asyncio.run(run())
    assert uncertain.fallback is True
    assert uncertain.stage == "lexical"
    assert rescued.selected == ["news"]
    assert rescued.stage == "llm"
    assert rescued.fallback is False
    # A confident lexical decision does not spend the classifier.
    assert confident.stage == "lexical"
    assert confident.selected == ["financials"]
