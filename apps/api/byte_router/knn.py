"""Byte kNN router (Phase 6) — route by the outcome of similar past queries.

A nonparametric complement to the learned router: for the current prompt's feature vector, find
the nearest past compare-pair feature vectors and take a similarity-weighted vote of their
outcome labels (1 = the strong model was worth it). Strongest at cold-start and on rare query
clusters where the parametric model has little signal. Pure (no I/O): the caller loads the
exemplars (from stored router_feature_json) and blends the score.
"""

from __future__ import annotations

import math
from typing import Any

from .learned import FEATURE_ORDER


def _vec(features: dict[str, float]) -> list[float]:
    return [float(features.get(name, 0.0) or 0.0) for name in FEATURE_ORDER]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def knn_score(exemplars: list[dict[str, Any]], query: dict[str, float], *, k: int = 15) -> tuple[float, float]:
    """Return (p_strong, weight): the similarity-weighted vote of the k nearest exemplars'
    labels, and a confidence weight in [0,1] from the neighbourhood similarity mass + coverage.
    Empty / no positive similarity -> (0.5, 0.0) so the caller's blend is a no-op."""
    q = _vec(query)
    scored: list[tuple[float, int]] = []
    for ex in exemplars:
        feats = ex.get("features")
        if not isinstance(feats, dict):
            continue
        sim = _cosine(q, _vec(feats))
        if sim > 0.0:
            scored.append((sim, 1 if int(ex.get("label", 0)) == 1 else 0))
    if not scored:
        return 0.5, 0.0
    scored.sort(key=lambda t: t[0], reverse=True)
    top = scored[: max(1, k)]
    sim_mass = sum(sim for sim, _ in top)
    if sim_mass <= 0.0:
        return 0.5, 0.0
    p_strong = sum(sim * label for sim, label in top) / sim_mass
    # Confidence: average neighbour similarity scaled by how much of k we actually filled.
    weight = min(1.0, (sim_mass / len(top)) * (len(top) / max(1, k)))
    return round(p_strong, 5), round(weight, 5)
