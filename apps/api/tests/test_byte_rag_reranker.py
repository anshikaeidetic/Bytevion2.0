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


def test_hybrid_mode_degrades_to_lexical_without_embedder() -> None:
    # With no local embedder configured, hybrid mode must behave exactly like lexical (the dense
    # signal is simply absent) — on-by-default stays safe until a model artifact is deployed.
    chunks = [
        _chunk("c0", "gradient descent minimizes the loss function over many steps"),
        _chunk("c1", "a banana bread recipe with walnuts and cinnamon"),
        _chunk("c2", "backpropagation computes gradients through the network layers"),
    ]
    lexical, m_lex = rerank_chunks("how does gradient descent work", chunks, mode="lexical")
    hybrid, m_hyb = rerank_chunks("how does gradient descent work", chunks, mode="hybrid")
    assert m_hyb["backend"] == "rrf_lexical"  # no embedder -> dense signal absent
    assert [r.chunk["id"] for r in hybrid] == [r.chunk["id"] for r in lexical]


def test_hybrid_uses_dense_signal_when_embedder_available(monkeypatch) -> None:
    # With a (stubbed) embedder available, the dense cosine signal joins the RRF fusion and the
    # backend reports hybrid; the on-topic chunk the embedder favours ranks first.
    import byte_rag.embedder as emb

    def fake_embed(texts, *, model_ref=""):
        # Query + "gradient" chunks point one way; off-topic chunks the other.
        return [[1.0, 0.0] if ("gradient" in t or "descent" in t) else [0.0, 1.0] for t in texts]

    monkeypatch.setattr(emb, "available", lambda: True)
    monkeypatch.setattr(emb, "embed_texts", fake_embed)
    chunks = [
        _chunk("c0", "banana bread recipe with walnuts"),
        _chunk("c1", "gradient descent minimizes the loss"),
    ]
    ranked, metrics = rerank_chunks("how does gradient descent work", chunks, mode="hybrid")
    assert metrics["backend"] == "rrf_hybrid"
    assert ranked[0].chunk["id"] == "c1"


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


def test_each_chunk_carries_the_learned_feature_vector() -> None:
    from byte_rag.learned import FEATURE_ORDER
    chunks = [_chunk("c0", "gradient descent minimizes the loss function over many steps"), _chunk("c1", "banana bread recipe with walnuts")]
    ranked, _ = rerank_chunks("how does gradient descent minimize the loss", chunks)
    assert all("features" in r.signals for r in ranked)
    assert set(ranked[0].signals["features"]) == set(FEATURE_ORDER)  # ready for R3 training/inference


def test_learned_model_joins_fusion_in_learned_mode() -> None:
    from byte_rag.learned import train_relevance_model
    examples = []
    for _ in range(8):  # a model that keys on bm25_score: high bm25 => relevant
        examples.append({"features": {"bm25_score": 5.0, "bm25_rank_norm": 1.0}, "label": 1, "weight": 1.0})
        examples.append({"features": {"bm25_score": 0.0, "bm25_rank_norm": 0.0}, "label": 0, "weight": 1.0})
    model = train_relevance_model(examples, org_id=1, version=1)
    chunks = [_chunk("c0", "banana bread recipe with walnuts"), _chunk("c1", "gradient descent loss function optimizer steps")]
    ranked, metrics = rerank_chunks("gradient descent loss", chunks, mode="learned", model=model)
    assert metrics["backend"] == "rrf_learned"     # the learned signal joined the fusion
    assert ranked[0].chunk["id"] == "c1"


def test_learned_mode_without_model_degrades_to_lexical() -> None:
    chunks = [_chunk("c0", "gradient descent loss"), _chunk("c1", "banana bread recipe")]
    _, metrics = rerank_chunks("gradient descent", chunks, mode="learned")
    assert metrics["backend"] in {"rrf_lexical", "rrf_hybrid"}  # no model supplied => no learned signal


# ---------------------------------------------------------------------------
# R4 fusion (Fix 5): learned + cross-encoder are INDEPENDENT RRF inputs.
# ---------------------------------------------------------------------------

def _train_bm25_model():
    from byte_rag.learned import train_relevance_model
    examples = []
    for _ in range(8):
        examples.append({"features": {"bm25_score": 5.0, "bm25_rank_norm": 1.0}, "label": 1, "weight": 1.0})
        examples.append({"features": {"bm25_score": 0.0, "bm25_rank_norm": 0.0}, "label": 0, "weight": 1.0})
    return train_relevance_model(examples, org_id=1, version=1)


def _stub_cross_encoder(monkeypatch, scores_by_marker: dict[str, float]):
    import byte_rag.cross_encoder as ce

    monkeypatch.setattr(ce, "available", lambda: True)

    def _score_pairs(query: str, texts: list[str]):
        return [next((score for marker, score in scores_by_marker.items() if marker in text), 0.0) for text in texts]

    monkeypatch.setattr(ce, "score_pairs", _score_pairs)


def test_cross_encoder_mode_with_model_fuses_both_signals(monkeypatch) -> None:
    # The regression: a promoted learned model used to REPLACE the cross-encoder (mode was rewritten
    # to "learned"). Both must join the fusion as independent RRF lists, reported as the combined
    # backend.
    _stub_cross_encoder(monkeypatch, {"gradient": 0.9, "banana": 0.1})
    model = _train_bm25_model()
    chunks = [_chunk("c0", "banana bread recipe with walnuts"), _chunk("c1", "gradient descent loss function optimizer steps")]
    ranked, metrics = rerank_chunks("gradient descent loss", chunks, mode="cross_encoder", model=model)
    assert metrics["backend"] == "rrf_cross_encoder_learned"
    assert ranked[0].chunk["id"] == "c1"


def test_cross_encoder_mode_without_model_reports_ce_backend(monkeypatch) -> None:
    _stub_cross_encoder(monkeypatch, {"gradient": 0.9, "banana": 0.1})
    chunks = [_chunk("c0", "banana bread recipe with walnuts"), _chunk("c1", "gradient descent loss function optimizer steps")]
    _, metrics = rerank_chunks("gradient descent loss", chunks, mode="cross_encoder")
    assert metrics["backend"] == "rrf_cross_encoder"


def test_cross_encoder_unavailable_with_model_keeps_learned_backend(monkeypatch) -> None:
    import byte_rag.cross_encoder as ce

    monkeypatch.setattr(ce, "available", lambda: False)
    model = _train_bm25_model()
    chunks = [_chunk("c0", "banana bread recipe with walnuts"), _chunk("c1", "gradient descent loss function optimizer steps")]
    _, metrics = rerank_chunks("gradient descent loss", chunks, mode="cross_encoder", model=model)
    # No local cross-encoder on the box: the learned signal still joins (previously this combination
    # was impossible — the model forced mode "learned" upstream).
    assert metrics["backend"] == "rrf_learned"


def test_cross_encoder_signal_genuinely_joins_the_fusion(monkeypatch) -> None:
    # Participation proof: with the CE list fused, the CE-preferred chunk gains fused (RRF) mass
    # relative to the CE-disfavored one versus the pure-lexical run of the SAME chunks. RRF is
    # rank-based, so this delta exists only if the CE scores actually entered the fusion.
    _stub_cross_encoder(monkeypatch, {"alpha": 0.95, "beta": 0.05})
    chunks = [
        _chunk("c0", "tcp handshake connection setup beta"),
        _chunk("c1", "tcp handshake connection setup alpha"),
    ]
    lexical, _ = rerank_chunks("tcp handshake connection setup", chunks, mode="lexical")
    fused_without = {r.chunk["id"]: r.signals["rrf"] for r in lexical}
    with_ce, metrics = rerank_chunks("tcp handshake connection setup", chunks, mode="cross_encoder")
    fused_with = {r.chunk["id"]: r.signals["rrf"] for r in with_ce}
    assert metrics["backend"] == "rrf_cross_encoder"
    gain_preferred = fused_with["c1"] - fused_without["c1"]
    gain_disfavored = fused_with["c0"] - fused_without["c0"]
    assert gain_preferred > gain_disfavored
