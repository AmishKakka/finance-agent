"""Cheap scorer: lexical patterns plus a hashed token embedding.

No model is downloaded. The embedding is a signed feature hash of the query
tokens, cosine-compared with each agent's description. It can confirm a
near-miss. It cannot select a label the lexical scorer barely saw.
"""

from __future__ import annotations

import hashlib
import math
import re

from ..config import Settings
from .catalog import AGENTS, AgentSpec

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?", re.IGNORECASE)
_DIMS = 256


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in _TOKEN.finditer(text or "")]


def hashed_vector(text: str, dims: int = _DIMS) -> list[float]:
    vector = [0.0] * dims
    tokens = tokenize(text)
    if not tokens:
        return vector
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:2], "little") % dims
        sign = 1.0 if digest[2] % 2 == 0 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def cosine(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    return max(0.0, sum(a * b for a, b in zip(left, right)))


def _stack(weights: list[float]) -> float:
    score = 0.0
    for weight in weights:
        score = 1.0 - (1.0 - score) * (1.0 - weight)
    return score


def lexical_score(query: str, spec: AgentSpec) -> float:
    weights = [weight for pattern, weight in spec.patterns if pattern.search(query)]
    return _stack(weights)


def embedding_scores(query: str) -> dict[str, float]:
    query_vector = hashed_vector(query)
    return {
        name: round(cosine(query_vector, hashed_vector(spec.description)), 4)
        for name, spec in AGENTS.items()
    }


def combine_score(lexical: float, embedding: float, settings: Settings) -> tuple[float, str]:
    """Return the label score and which channel decided it.

    A label already at the select threshold stays lexical, so a hash collision
    cannot add a specialist the patterns already rejected. Inside the uncertain
    band, a strong cosine can confirm the label. Below the band, the embedding
    is ignored for selection and only logged.
    """
    if lexical >= settings.select_threshold:
        return lexical, "lexical"
    if (
        lexical >= settings.uncertain_low
        and embedding >= settings.embedding_confirm_min
    ):
        confirmed = (
            settings.lexical_weight * lexical + settings.embedding_weight * embedding
        )
        return min(1.0, confirmed), "embedding"
    return lexical, "lexical"


def score_query(query: str, settings: Settings) -> tuple[dict[str, float], dict[str, float], dict[str, str]]:
    embeddings = embedding_scores(query)
    scores: dict[str, float] = {}
    channels: dict[str, str] = {}
    for name, spec in AGENTS.items():
        lexical = lexical_score(query, spec)
        combined, channel = combine_score(lexical, embeddings[name], settings)
        scores[name] = round(combined, 4)
        channels[name] = channel
    return scores, embeddings, channels
