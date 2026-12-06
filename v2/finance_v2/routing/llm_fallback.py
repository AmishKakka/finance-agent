"""Optional LLM fallback behind ADK's classifier interface.

The cheap scorer is the default. This module builds one shared LlmClassifier
when GEMINI_API_KEY is set, and asks a Binary question per specialist. That is
the same shape as v1's Noul questions and as KiteBrief's Jev nouls, but the
call goes through ADK so there is one model registry instead of a second SDK.

ClassifierNode is not used here. In ADK 2.15.1 it routes a single Choice or
Binary answer, and this router is multi-label.
"""

from __future__ import annotations

from typing import Protocol

from .catalog import AGENTS


class ScoreClassifier(Protocol):
    async def classify_agents(self, query: str, ticker: str) -> dict[str, float]:
        """Return a probability in [0, 1] for every specialist name."""


def agent_questions() -> dict:
    """ADK Binary questions, one per specialist. Imported lazily."""
    from google.adk.labs.classifiers import Binary

    questions = {}
    for name, spec in AGENTS.items():
        questions[name] = Binary(
            instructions=(
                f"Does this query need the {name} specialist? {spec.description}"
            ),
            criteria=(
                "True when the query asks for that kind of evidence. "
                "False when another specialist covers it, or the question is too vague."
            ),
        )
    return questions


class AdkBinaryClassifier:
    """Adapts google.adk.labs.classifiers.BaseClassifier to ScoreClassifier."""

    def __init__(self, classifier) -> None:
        self._classifier = classifier

    async def classify_agents(self, query: str, ticker: str) -> dict[str, float]:
        from google.adk.labs.classifiers import BinaryAnswer

        response = await self._classifier.classify(
            input=f"Ticker: {ticker or 'not specified'}\nUser query: {query}",
            questions=agent_questions(),
        )
        scores: dict[str, float] = {}
        for name in AGENTS:
            answer = response.answers.get(name)
            if isinstance(answer, BinaryAnswer):
                scores[name] = float(answer.probability)
            else:
                scores[name] = 0.0
        return scores


def build_gemini_classifier(model: str, api_key: str) -> AdkBinaryClassifier | None:
    """Construct one LlmClassifier. Returns None when no key is configured.

    The key is read by google-genai from the environment. We set it here only
    for the process, and only when the caller already loaded it from the
    environment. It is not written to disk.
    """
    if not api_key:
        return None
    import os

    os.environ.setdefault("GEMINI_API_KEY", api_key)
    from google.adk.labs.classifiers import LlmClassifier

    return AdkBinaryClassifier(LlmClassifier(model=model))
