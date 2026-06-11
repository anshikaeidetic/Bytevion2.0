from __future__ import annotations

import json

from byte_attachments.densify import densify, set_summarizer
from byte_attachments.engine import (
    DENSE_VERSION,
    CanonicalDocument,
    DocumentSection,
    approx_tokens,
    canonical_from_dict,
    dense_to_prompt,
    section_text_to_prompt,
)


def _section(index: int, title: str, text: str, kind: str = "section", meta: dict | None = None) -> DocumentSection:
    return DocumentSection(
        section_id=f"s{index}",
        kind=kind,
        title=title,
        text=text,
        token_estimate=approx_tokens(text),
        meta=meta or {},
    )


def _doc(sections: list[DocumentSection], file_kind: str = "text", filename: str = "report.txt") -> CanonicalDocument:
    return CanonicalDocument(
        file_kind=file_kind,
        filename=filename,
        status="ready",
        sections=sections,
        token_estimate=sum(section.token_estimate for section in sections),
        extractor="text@1",
    )


def _large_doc() -> CanonicalDocument:
    sections = []
    for index in range(6):
        body = " ".join(
            f"Topic {index} sentence {n} measures rollout metric {index}{n} across the Byte platform in detail."
            for n in range(20)
        )
        sections.append(_section(index, f"Topic {index}", body))
    return _doc(sections)


def test_densify_produces_one_digest_per_section() -> None:
    doc = _large_doc()
    dense = densify(doc)
    assert dense.version == DENSE_VERSION
    assert len(dense.section_digests) == len(doc.sections)
    assert dense.method == "extractive"


def test_densify_reduces_tokens() -> None:
    doc = _large_doc()
    dense = densify(doc)
    assert 0 < dense.dense_token_estimate < doc.token_estimate * 0.6


def test_key_claims_are_verbatim() -> None:
    doc = _large_doc()
    dense = densify(doc)
    for digest, section in zip(dense.section_digests, doc.sections, strict=False):
        assert digest.key_claims
        for claim in digest.key_claims:
            assert claim in section.text


def test_densify_is_deterministic() -> None:
    doc = _large_doc()
    doc.dense = densify(doc)
    first = dense_to_prompt(doc)
    doc.dense = densify(doc)
    assert dense_to_prompt(doc) == first


def test_table_section_yields_facts() -> None:
    table = _section(
        0,
        "Sales",
        "region,units\nnorth,10\nsouth,20\neast,30\nwest,40",
        kind="table",
        meta={"columns": ["region", "units"], "row_count": 4},
    )
    dense = densify(_doc([table], file_kind="table", filename="sales.csv"))
    assert len(dense.section_facts) == 1
    facts = dense.section_facts[0]
    assert facts.columns == ["region", "units"]
    assert facts.aggregates


def test_dense_round_trips_through_dict() -> None:
    doc = _large_doc()
    doc.dense = densify(doc)
    restored = canonical_from_dict(json.loads(json.dumps(doc.to_dict())))
    assert restored.dense is not None
    assert restored.dense.version == DENSE_VERSION
    assert len(restored.dense.section_digests) == len(doc.sections)
    assert dense_to_prompt(restored) == dense_to_prompt(doc)


def test_missing_dense_key_parses_to_none() -> None:
    raw = _doc([_section(0, "Only", "A short section of text here.")]).to_dict()
    raw.pop("dense", None)
    assert canonical_from_dict(raw).dense is None


def test_summarizer_hook_is_used_when_set() -> None:
    doc = _large_doc()
    set_summarizer(lambda text: "model gist line")
    try:
        dense = densify(doc)
        assert dense.method == "extractive+model"
        assert any(digest.gist == "model gist line" for digest in dense.section_digests)
    finally:
        set_summarizer(None)
    assert densify(doc).method == "extractive"


def test_section_text_to_prompt_renders_only_requested_sections() -> None:
    doc = _large_doc()
    rendered = section_text_to_prompt(doc, ["s0", "s2"])
    assert "Topic 0" in rendered and "Topic 2" in rendered
    assert "Topic 1" not in rendered


def test_plan_dense_prefix_is_question_independent() -> None:
    from byte_attachments.optimizer import plan_dense

    doc = _large_doc()
    doc.dense = densify(doc)
    first = plan_dense(doc, "What does topic 0 measure?")
    second = plan_dense(doc, "Summarize topic 3 for me.")
    assert first.dense_prefix and first.dense_prefix == second.dense_prefix


def test_plan_dense_without_dense_falls_back() -> None:
    from byte_attachments.optimizer import plan_dense

    plan = plan_dense(_large_doc(), "anything at all")
    assert plan.dense_prefix == ""
    assert plan.level_used == "none"


def test_plan_dense_escalates_an_anchored_question() -> None:
    from byte_attachments.optimizer import plan_dense

    doc = _large_doc()
    doc.dense = densify(doc)
    plan = plan_dense(doc, "Explain rollout metric 40 in measured detail.")
    assert plan.escalated_section_ids
    assert plan.escalation_text


def test_densify_collapses_repeated_transcript_segments() -> None:
    sections = [
        _section(0, "Transcript", "Audio transcript, two minutes long.", kind="media"),
        _section(1, "00:01", "We are draining the connections now before the rollback.", kind="transcript"),
        _section(2, "00:03", "We are draining the connections now before the rollback.", kind="transcript"),
        _section(3, "00:05", "We are draining the connections now before the rollback.", kind="transcript"),
        _section(4, "00:07", "Then the rollback completes cleanly and traffic resumes.", kind="transcript"),
    ]
    doc = _doc(sections, file_kind="audio", filename="call.mp3")
    dense = densify(doc)
    assert len(dense.section_digests) < len(sections)
    gists = [digest.gist.lower() for digest in dense.section_digests]
    assert any("draining the connections" in gist for gist in gists)
    assert any("rollback completes" in gist for gist in gists)


def test_figures_keep_trailing_units() -> None:
    # Regression (the incident corruption): the digest used to capture only the label
    # BEFORE a figure, so "Notice period of 1.5 weeks" rendered as "... 1.5" and the
    # model verbalized a unitless duration ("one unit of time").
    doc = _doc([
        _section(0, "Terms", "Notice period of 1.5 weeks applies to every departure. The retention bonus vests over 4 years thereafter."),
    ])
    dense = densify(doc)
    rendered = " ".join(dense.section_digests[0].numbers)
    assert "1.5 weeks" in rendered
    assert "4 years" in rendered


def test_glued_currency_suffix_is_preserved() -> None:
    doc = _doc([
        _section(0, "Raise", "The company closed a $3M raise and projects $1.2bn revenue."),
    ])
    dense = densify(doc)
    rendered = " ".join(dense.section_digests[0].numbers)
    assert "$3M" in rendered
    assert "$1.2bn" in rendered


def test_unit_capture_stops_at_punctuation_and_stopwords() -> None:
    doc = _doc([
        _section(0, "Mixed", "Headcount reached 250, growing fast. The budget is 12 and the team is happy."),
    ])
    dense = densify(doc)
    rendered = " ".join(dense.section_digests[0].numbers)
    # "250," ends at the comma — no prose ridealong; "12 and ..." stops at the stopword.
    assert "250 growing" not in rendered
    assert "12 and" not in rendered


def test_unit_capture_growth_is_bounded() -> None:
    # The trailing-unit capture adds AT MOST two short tokens per figure (the unit),
    # so a rendered number entry is label(<=3 words) + figure + <=2 unit words — the
    # digest stays a digest. Also sanity: the dense layer remains far smaller than
    # the document it summarizes.
    doc = _large_doc()
    dense = densify(doc)
    for digest in dense.section_digests:
        for entry in digest.numbers:
            assert len(entry.split()) <= 7, entry
    total = sum(d.token_estimate for d in dense.section_digests)
    assert total < doc.token_estimate
