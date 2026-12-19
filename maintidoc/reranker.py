"""A small bilingual reranker using lexical and retrieval-rank features."""
import json
import math
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

MODEL = Path(__file__).with_name("reranker-v1.json")


def tokens(text: str) -> set[str]:
    normalized = unicodedata.normalize("NFKD", text.lower())
    return set(re.findall(r"[a-z0-9-]+", "".join(
        char for char in normalized if not unicodedata.combining(char)
    )))


def features(query: str, candidate: str, rank: int) -> tuple[float, ...]:
    q, c = tokens(query), tokens(candidate)
    shared = q & c
    return (len(shared) / max(1, len(q)), len(shared) / max(1, len(q | c)),
            float(any(any(ch.isdigit() for ch in t) for t in shared)),
            1 / (rank + 1))


@lru_cache(maxsize=1)
def weights() -> tuple[float, ...]:
    return tuple(json.loads(MODEL.read_text(encoding="utf-8"))["weights"])


def score(xs: tuple[float, ...], adapted: bool = True) -> float:
    coefficients = weights() if adapted else (1.0, 0.5, 0.25, 1.2)
    return sum(weight * x for weight, x in zip(coefficients, xs))


def fit(preferences: list[tuple[float, ...]]) -> list[float]:
    """Fit a pairwise logistic objective on relevant-minus-irrelevant features."""
    coefficients = [1.0, 0.5, 0.25, 1.2]
    for _ in range(250):
        gradient = [0.0] * len(coefficients)
        for xs in preferences:
            z = sum(a * b for a, b in zip(coefficients, xs))
            error = 1 / (1 + math.exp(-z)) - 1
            for index, value in enumerate(xs):
                gradient[index] += error * value
        coefficients = [
            weight - 0.8 * (change / len(preferences) + 0.015 * weight)
            for weight, change in zip(coefficients, gradient)
        ]
    return coefficients
