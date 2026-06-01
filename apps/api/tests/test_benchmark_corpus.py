from __future__ import annotations

from byte_api.benchmark_corpus import CORPUS, corpus_families, corpus_rows


def test_corpus_rows_cover_all_families_with_prompts() -> None:
    rows = corpus_rows()
    assert len(rows) >= 20
    assert all(r.get("family") and r.get("prompt") for r in rows)
    # Every legacy benchmark family is represented, so explicit family selection stays backward-compatible.
    fams = set(corpus_families())
    assert {"coding", "code_edit", "structured_output", "tool_rag", "full_generation", "long_chat", "cache_adversarial", "repeated_prompts", "near_duplicates", "unique_prompts"} <= fams


def test_rag_cases_carry_relevant_neardup_and_distractor_chunks() -> None:
    rag = [r for r in corpus_rows() if r.get("rag_chunks")]
    assert rag, "expected RAG cases that exercise the reranker"
    for r in rag:
        chunks = r["rag_chunks"]
        assert len(chunks) >= 3  # at least relevant + near-duplicate + distractor
        assert all({"id", "source", "text"} <= set(c) for c in chunks)
        assert len({c["id"] for c in chunks}) == len(chunks)  # ids unique within a case


def test_family_filter_and_limit() -> None:
    only_rag = corpus_rows(families=("tool_rag",))
    assert only_rag and all(r["family"] == "tool_rag" for r in only_rag)
    assert len(corpus_rows(limit=3)) == 3
    assert corpus_rows(families=("does_not_exist",)) == []


def test_rows_are_copies_not_shared_references() -> None:
    rows = corpus_rows()
    rows[0]["prompt"] = "MUTATED"
    assert CORPUS[0]["prompt"] != "MUTATED"  # mutating a returned row must not corrupt the corpus


def test_structured_output_cases_declare_a_contract() -> None:
    for r in corpus_rows(families=("structured_output",)):
        assert isinstance(r.get("metadata"), dict) and r["metadata"].get("output_contract")
