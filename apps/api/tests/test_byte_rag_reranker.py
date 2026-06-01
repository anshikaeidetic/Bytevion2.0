from __future__ import annotations

from byte_rag import RERANK_SCORE_KEY, rerank_chunks
from byte_rag.reranker import _mmr_order, _rrf_fuse


def _chunk(cid: str, text: str, source: str = "") -> dict[str, str]:
    return {"id": cid, "source": source, "text": text}


def test_rrf_fuse_is_deterministic_and_rank_based() -> None:
    # Two rankers disagree; RRF rewards the chunk both rank highly and is deterministic.
    bm25 = [0.1, 9.0, 3.0]      # ranks: idx1 > idx2 > idx0
    semantic = [5.0, 4.0, 0.0]  # ranks: idx0 > idx1 > idx2
    fused = _rrf_fuse([bm25, semantic])
    assert fused == _rrf_fuse([bm25, semantic])
    assert set(fused) == {0, 1, 2}
    # idx1 (1st + 2nd) beats idx2 (2nd + 3rd).
    assert fused[1] > fused[2]


def test_rerank_orders_by_relevance_and_carries_order() -> None:
    chunks = [
        _chunk("c0", "the weather is mild today and the sky is clear"),
        _chunk("c1", "gradient descent optimizes the loss function by following the gradient"),
        _chunk("c2", "a recipe for banana bread with walnuts"),
    ]
    ranked, metrics = rerank_chunks("how does gradient descent minimize the loss function", chunks)
    assert metrics["status"] == "applied"
    assert metrics["backend"] == "rrf_lexical"
    # The on-topic chunk ranks first; every returned chunk carries the final order forward, descending.
    assert ranked[0].chunk["id"] == "c1"
    assert all(RERANK_SCORE_KEY in r.chunk for r in ranked)
    assert ranked[0].score == 1.0 and ranked[0].score >= ranked[-1].score
    assert ranked[0].signals["bm25"] > 0.0


def test_mmr_flags_near_duplicates_without_dropping() -> None:
    # c0 and c1 are identical text (similarity 1.0); MMR flags the duplicate but keeps all chunks
    # so the token budget downstream — not the reranker — decides what fits.
    dup = "gradient descent minimizes the loss function by following the negative gradient"
    chunks = [_chunk("c0", dup), _chunk("c1", dup), _chunk("c2", "banana bread recipe with walnuts and cinnamon")]
    ranked, metrics = rerank_chunks("gradient descent loss function", chunks)
    kept_ids = [r.chunk["id"] for r in ranked]
    assert metrics["mmr_dropped"] >= 1
    assert len(kept_ids) == 3 and len(set(kept_ids)) == 3


def test_mmr_order_demotes_duplicate_and_counts_it() -> None:
    # Identical term lists -> similarity 1.0 -> the second is flagged as a near-duplicate.
    fused = {0: 0.9, 1: 0.8}
    terms = [["gradient", "descent", "loss"], ["gradient", "descent", "loss"]]
    order, dropped = _mmr_order(fused, terms)
    assert order == [0, 1]
    assert dropped == 1


def test_empty_and_queryless_inputs_are_safe() -> None:
    assert rerank_chunks("anything", [])[0] == []
    # No usable query terms -> original order preserved, no crash.
    chunks = [_chunk("c0", "alpha beta"), _chunk("c1", "gamma delta")]
    ranked, metrics = rerank_chunks("", chunks)
    assert [r.chunk["id"] for r in ranked] == ["c0", "c1"]
    assert metrics["status"] == "applied"


def test_top_n_truncates() -> None:
    chunks = [
        _chunk("c0", "kubernetes pods schedule onto worker nodes via the control plane"),
        _chunk("c1", "photosynthesis converts sunlight into chemical energy in chloroplasts"),
        _chunk("c2", "the french revolution began in seventeen eighty nine"),
        _chunk("c3", "tcp uses a three way handshake to establish a connection"),
        _chunk("c4", "espresso is brewed by forcing pressurized hot water through coffee"),
        _chunk("c5", "matrix multiplication is associative but not commutative"),
    ]
    ranked, _ = rerank_chunks("how does tcp establish a connection", chunks, top_n=3)
    assert len(ranked) == 3
