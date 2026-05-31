from __future__ import annotations

from byte_router.engine import feature_vector
from byte_router.knn import knn_score


def test_knn_score_votes_by_similarity() -> None:
    hard = feature_vector("prove the theorem and derive the gradient of the loss function rigorously")
    easy = feature_vector("hi there")
    exemplars: list[dict[str, object]] = []
    for _ in range(20):
        exemplars.append({"features": hard, "label": 1})  # strong was worth it on hard queries
        exemplars.append({"features": easy, "label": 0})   # efficiency held on easy ones
    p_hard, w_hard = knn_score(exemplars, hard, k=10)
    p_easy, w_easy = knn_score(exemplars, easy, k=10)
    # A query's nearest neighbours share its label, so the vote separates hard from easy.
    assert p_hard > 0.5 > p_easy
    assert 0.0 < w_hard <= 1.0
    assert 0.0 < w_easy <= 1.0


def test_knn_score_empty_is_neutral_noop() -> None:
    # No exemplars -> neutral score, zero weight, so the caller's blend is a no-op.
    p, w = knn_score([], feature_vector("anything"), k=10)
    assert p == 0.5
    assert w == 0.0
