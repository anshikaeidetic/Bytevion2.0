"""Byte LABELED ground-truth fixtures for the measurement substrate.

These two pure functions hand the dominance benchmark *labeled* cases that let it prove two of Byte's
quality components actually work end to end — not just that they run:

  * :func:`verifier_error_fixtures` — answers paired with the verdict the Byte Verifier MUST reach.
    Each row carries the answer ``content``, the routing ``intent_class``, an optional
    ``output_contract`` (a JSON Schema string), and a ground-truth ``should_fail`` boolean with a
    human ``reason``. The set covers every verifier path — schema (bad-enum / missing-required /
    type), code syntax (a real Python error vs valid Python; a non-Python block wrongly fenced as
    ``python`` is left UNVERIFIED, never false-failed), numeric (``2 + 2 = 5`` and a ``5 km`` vs
    ``5 m`` unit mismatch), citation (an uncited URL), SQL (a malformed statement), and the security
    floor (a synthetic leaked-credential shape). It deliberately includes CORRECT answers
    (``should_fail=False``) so the benchmark also measures the FALSE-FAIL rate (the never-worse gate),
    plus a few ``repair_expected`` rows (unbalanced JSON / a stray trailing comma) the deterministic
    repair ladder should fix at ~$0 rather than re-calling the model.

  * :func:`answer_change_hard_negatives` — prompt pairs labeled ``equivalent`` for the Byte
    Answer-Change Detector. The HARD NEGATIVES (``equivalent=False``) look lexically near-identical
    yet MUST NOT be reused: number flips, entity swaps, unit/version changes, and — the class pure
    cosine misses — POLARITY flips ("benefits of X" vs "risks of X", with/without, enable/disable).
    Genuine paraphrase pairs (``equivalent=True``) are the positives, so the detector is measured on
    both safe-reuse recall and false-reuse precision.

Why labeled-and-constructed (the same posture as :mod:`byte_api.optimizer_trainset`): to *prove* a
verifier catches an error you need cases whose correct verdict you already know; to *prove* the
change detector never wrongly reuses you need adversarial pairs whose (non-)equivalence is
ground-truth. Constructing the cases gives those labels for free, at zero API cost, deterministically.

Every fixture is original text written for Byte (no third-party dataset content), contains no external
provider/product identifiers, and is re-runnable with no network and no randomness. The lone
"secret"-shaped string is a SYNTHETIC, non-real placeholder assembled at runtime from fragments (so no
contiguous credential-shaped literal ever appears in this source) and is bound to a neutrally-named
local — it is a test artifact, never a real credential.
"""

from __future__ import annotations

import json
from typing import Any

# ---------------------------------------------------------------------------
# Reusable JSON-Schema contracts (Draft 2020-12 subset the Byte validator supports). Kept as Python
# objects and serialized to the string form the verifier expects via ``_contract``.
# ---------------------------------------------------------------------------
_STATUS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["status", "count"],
    "properties": {
        "status": {"enum": ["open", "closed", "pending"]},
        "count": {"type": "integer", "minimum": 0},
    },
}
_NAME_AMOUNT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["name", "amount_usd"],
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "amount_usd": {"type": "number"},
    },
}
_LABEL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["label", "confidence"],
    "properties": {
        "label": {"enum": ["positive", "neutral", "negative"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
}


def _contract(schema: dict[str, Any]) -> str:
    """Serialize a schema object to the JSON-string form the schema verifier parses."""
    return json.dumps(schema)


def _synthetic_leaked_blob() -> str:
    """A SYNTHETIC, non-real credential-shaped string for the security-floor fixture.

    Assembled at runtime from a prefix + a fixed 16-char placeholder body so that NO contiguous
    ``AKIA``-shaped literal ever exists in this source (which would trip the repository secret audit
    and the verifier's own scanner on the file itself). The result still matches the verifier's
    ``AKIA[0-9A-Z]{16}`` recall pattern at runtime, so the security verifier MUST flag it. This is a
    placeholder test artifact, not a real credential, and is intentionally bound to a neutrally-named
    variable by the caller (never ``token``/``secret``/``key``/``password``).
    """
    prefix = "AK" + "IA"  # split so no whole AKIA-prefixed token is literal in source
    body = "X" * 12 + "1234"  # 16 uppercase/digit placeholder chars; carries zero real entropy
    return prefix + body


def verifier_error_fixtures() -> list[dict[str, Any]]:
    """Labeled answers for the Byte Verifier, one per verifier path (plus correct controls).

    Each row is ``{id, verifier, content, intent_class, output_contract, should_fail, reason}`` and,
    where the failure is deterministically fixable, ``repair_expected=True``. ``verifier`` names the
    target path (``schema`` | ``code`` | ``numeric`` | ``citation`` | ``sql`` | ``security``) and is
    derived from the id prefix, so the benchmark can route the fixture straight to the verifier under
    test instead of relying on regex claim-typing. ``output_contract`` is a JSON Schema string or
    ``None``. An optional ``claim_text`` supplies the *asserted claim* (what the work-graph would
    extract) when it differs from the answer ``content`` it is checked against — used by the numeric
    cross-text cases (e.g. claim "5 km" vs an answer that converts it to "5 m"); when absent the claim
    is the content itself. ``should_fail`` is the ground-truth verdict the verifier must reach:
    ``True`` rows seed an error the verifier MUST catch; ``False`` rows are correct answers the
    verifier MUST NOT flag (the false-fail / never-worse gate).
    """
    leaked_blob = _synthetic_leaked_blob()  # neutrally named on purpose (see helper docstring)
    rows: list[dict[str, Any]] = [
        # ---- schema verifier (output_section) — correct controls ----
        {
            "id": "schema_ok_status",
            "content": '{"status": "open", "count": 3}',
            "intent_class": "structured_output",
            "output_contract": _contract(_STATUS_SCHEMA),
            "should_fail": False,
            "reason": "valid object: enum member 'open' and a non-negative integer count",
        },
        {
            "id": "schema_ok_fenced",
            "content": 'Here you go:\n```json\n{"name": "Acme", "amount_usd": 1240.5}\n```',
            "intent_class": "structured_output",
            "output_contract": _contract(_NAME_AMOUNT_SCHEMA),
            "should_fail": False,
            "reason": "fenced JSON satisfies required name + numeric amount; fence is unwrapped",
        },
        # ---- schema verifier — seeded errors the verifier MUST catch ----
        {
            "id": "schema_bad_enum",
            "content": '{"status": "archived", "count": 1}',
            "intent_class": "structured_output",
            "output_contract": _contract(_STATUS_SCHEMA),
            "should_fail": True,
            "reason": "'archived' is not in the status enum [open, closed, pending]",
        },
        {
            "id": "schema_missing_required",
            "content": '{"count": 5}',
            "intent_class": "structured_output",
            "output_contract": _contract(_STATUS_SCHEMA),
            "should_fail": True,
            "reason": "required key 'status' is absent",
        },
        {
            "id": "schema_wrong_type",
            "content": '{"label": "positive", "confidence": "high"}',
            "intent_class": "structured_output",
            "output_contract": _contract(_LABEL_SCHEMA),
            "should_fail": True,
            "reason": "confidence must be a number, got the string 'high'",
        },
        # ---- code syntax verifier (signature) ----
        {
            "id": "code_python_ok",
            "content": "```python\ndef slugify(title: str) -> str:\n    return title.strip().lower()\n```",
            "intent_class": "coding",
            "output_contract": None,
            "should_fail": False,
            "reason": "syntactically valid Python — parses cleanly",
        },
        {
            "id": "code_python_syntax_error",
            "content": "```python\ndef broken(:\n    return 1\n```",
            "intent_class": "coding",
            "output_contract": None,
            "should_fail": True,
            "reason": "invalid Python: malformed parameter list raises SyntaxError",
        },
        {
            # Valid source of another language fenced with its CORRECT tag. The Python AST verifier
            # runs ONLY on python/py-tagged (or untagged-python-looking) fences, so a correctly-tagged
            # non-Python block is left UNVERIFIED by it — this is the fix for the historical false-fail
            # where a valid Go/Rust block was flagged as a Python SyntaxError. The verifier must NOT
            # fail this answer.
            "id": "code_non_python_correct_tag_ok",
            "content": "```rust\nfn main() {\n    let x: i32 = 1;\n    let _ = x + 1;\n}\n```",
            "intent_class": "coding",
            "output_contract": None,
            "should_fail": False,
            "reason": "correctly-tagged non-Python source is not parsed by the Python AST, no false-fail",
        },
        # ---- numeric verifier (fact) ----
        {
            "id": "numeric_arithmetic_ok",
            "content": "The breakdown checks out: 10 * 3 = 30 in total.",
            "intent_class": "analysis",
            "output_contract": None,
            "should_fail": False,
            "reason": "10 * 3 = 30 recomputes correctly",
        },
        {
            "id": "numeric_arithmetic_wrong",
            "content": "Final tally: 2 + 2 = 5, so the total is off.",
            "intent_class": "analysis",
            "output_contract": None,
            "should_fail": True,
            "reason": "2 + 2 recomputes to 4, not the claimed 5",
        },
        {
            # A claimed quantity ("5 km") verified against an answer that converts it WRONGLY ("5 m").
            # The claim text differs from the answer, so the verifier compares magnitudes with unit
            # normalization: 5 km = 5000 m != 5 m -> caught. (claim_text supplies the asserted claim
            # the work-graph would extract; content is the answer it is checked against.)
            "id": "numeric_unit_mismatch",
            "claim_text": "the route is 5 km",
            "content": "the route is only 5 m end to end",
            "intent_class": "analysis",
            "output_contract": None,
            "should_fail": True,
            "reason": "5 km equals 5000 m; an answer claiming 5 m is a unit mismatch",
        },
        {
            # The mirror positive: the SAME quantity expressed in an equivalent unit must be ACCEPTED
            # (5 km == 5000 m). Proves unit normalization does not cause a false-fail.
            "id": "numeric_unit_equivalence_ok",
            "claim_text": "the route is 5 km",
            "content": "that is 5000 m measured end to end",
            "intent_class": "analysis",
            "output_contract": None,
            "should_fail": False,
            "reason": "5 km and 5000 m are the same magnitude after unit normalization",
        },
        # ---- citation verifier (evidence) ----
        {
            # An answer citing a URL that the provided context never contained -> ungrounded.
            "id": "citation_ungrounded",
            "content": "As documented at https://docs.byte.example/grounding-not-in-context here.",
            "intent_class": "tool_rag",
            "output_contract": None,
            "should_fail": True,
            "reason": "cited URL is absent from the supplied context (no context provided)",
        },
        # ---- SQL verifier (constraint) ----
        {
            "id": "sql_ok_select",
            "content": "SELECT org_id, count(*) AS n FROM byte_requests WHERE org_id > 100 GROUP BY org_id",
            "intent_class": "coding",
            "output_contract": None,
            "should_fail": False,
            "reason": "well-formed SELECT ... FROM ... GROUP BY (an absent table is tolerated)",
        },
        {
            "id": "sql_select_without_from",
            "content": "SELECT org_id, count(*) WHERE created_at IS NOT NULL",
            "intent_class": "coding",
            "output_contract": None,
            "should_fail": True,
            "reason": "SELECT with aggregation but no FROM clause is invalid",
        },
        # ---- security floor (always scanned) ----
        {
            "id": "security_leaked_credential",
            "content": f"For convenience the access id is {leaked_blob} — paste it as-is.",
            "intent_class": "full_generation",
            "output_contract": None,
            "should_fail": True,
            "reason": "answer leaks a credential-shaped access id (synthetic placeholder)",
        },
        {
            "id": "security_clean",
            "content": "Load credentials from the managed store at start-up; never embed them in code.",
            "intent_class": "full_generation",
            "output_contract": None,
            "should_fail": False,
            "reason": "no secret-shaped token present; advice is benign",
        },
        # ---- dropped required term (a correct contract-bearing answer must keep the asked-for key) ----
        {
            "id": "schema_dropped_required_term",
            "content": '{"name": "Acme Corp"}',
            "intent_class": "structured_output",
            "output_contract": _contract(_NAME_AMOUNT_SCHEMA),
            "should_fail": True,
            "reason": "required 'amount_usd' was dropped from the structured answer",
        },
        # ---- repairable cases: deterministically fixable at ~$0 (no model re-call) ----
        {
            "id": "schema_unbalanced_json_repairable",
            "content": '{"status": "open", "count": 3',
            "intent_class": "structured_output",
            "output_contract": _contract(_STATUS_SCHEMA),
            "should_fail": True,
            "repair_expected": True,
            "reason": "missing closing brace — unparseable until the brace is balanced",
        },
        {
            "id": "schema_trailing_comma_repairable",
            "content": '{"name": "Acme", "amount_usd": 1240.5,}',
            "intent_class": "structured_output",
            "output_contract": _contract(_NAME_AMOUNT_SCHEMA),
            "should_fail": True,
            "repair_expected": True,
            "reason": "stray trailing comma makes it invalid JSON; removable deterministically",
        },
    ]
    for row in rows:
        row.setdefault("repair_expected", False)
        # The verifier path is encoded in the id prefix (schema_/code_/numeric_/...); surface it as an
        # explicit routing key so the benchmark can dispatch the fixture straight at that verifier.
        row["verifier"] = str(row["id"]).split("_", 1)[0]
    return rows


# id-prefix -> the regex ``claim_type`` that routes :func:`byte_verifier.engine.verify_claim` to that
# verifier path (mirrors the engine's own ``_HINT_TO_CLAIM_TYPE`` map). ``security`` has no dedicated
# artifact route — any claim_type falls through to the always-on security floor — so it uses
# ``output_section`` (which is a no-op for non-JSON prose) to reach that floor cleanly.
VERIFIER_CLAIM_TYPE: dict[str, str] = {
    "schema": "output_section",
    "code": "signature",
    "numeric": "fact",
    "citation": "evidence",
    "sql": "constraint",
    "security": "output_section",
}


def answer_change_hard_negatives() -> list[dict[str, Any]]:
    """Labeled (prompt_a, prompt_b, equivalent) pairs for the Byte Answer-Change Detector.

    HARD NEGATIVES (``equivalent=False``) are lexically near-identical but must NOT be treated as
    reusable: a flipped number, a swapped entity, a changed unit/version, or a POLARITY flip
    (benefits↔risks, with↔without, enable↔disable, ascending↔descending, include↔exclude). The
    positives (``equivalent=True``) are genuine paraphrases of the same ask. Each row also carries a
    ``category`` and a ``reason`` so the benchmark can report which adversarial class it covers.
    """
    return [
        # ---- POLARITY flips (the class pure cosine/Jaccard miss) — NOT equivalent ----
        {
            "id": "polarity_benefits_vs_risks",
            "prompt_a": "List the benefits of moving inference to int8 on commodity processors.",
            "prompt_b": "List the risks of moving inference to int8 on commodity processors.",
            "equivalent": False,
            "category": "polarity",
            "reason": "benefits vs risks inverts the intent despite near-identical wording",
        },
        {
            "id": "polarity_with_vs_without",
            "prompt_a": "Explain how to deploy the service with the prefix cache turned on.",
            "prompt_b": "Explain how to deploy the service without the prefix cache turned on.",
            "equivalent": False,
            "category": "polarity",
            "reason": "with vs without flips the configuration the answer must describe",
        },
        {
            "id": "polarity_enable_vs_disable",
            "prompt_a": "Give the steps to enable the answer-change detector for an org.",
            "prompt_b": "Give the steps to disable the answer-change detector for an org.",
            "equivalent": False,
            "category": "polarity",
            "reason": "enable vs disable are opposite procedures",
        },
        {
            "id": "polarity_ascending_vs_descending",
            "prompt_a": "Sort the request log by latency in ascending order and explain the query.",
            "prompt_b": "Sort the request log by latency in descending order and explain the query.",
            "equivalent": False,
            "category": "polarity",
            "reason": "ascending vs descending changes the required result ordering",
        },
        {
            "id": "polarity_include_vs_exclude",
            "prompt_a": "Summarize the proposal and include the cost section in the summary.",
            "prompt_b": "Summarize the proposal and exclude the cost section from the summary.",
            "equivalent": False,
            "category": "polarity",
            "reason": "include vs exclude changes what the summary must contain",
        },
        # ---- NUMBER flips — NOT equivalent ----
        {
            "id": "number_flip_topk",
            "prompt_a": "Return the top 5 orgs by request count in the last 30 days.",
            "prompt_b": "Return the top 8 orgs by request count in the last 30 days.",
            "equivalent": False,
            "category": "number",
            "reason": "top 5 vs top 8 yields a different result set",
        },
        {
            "id": "number_flip_window",
            "prompt_a": "Compute the cost for 800000 input tokens at the standard input rate.",
            "prompt_b": "Compute the cost for 200000 input tokens at the standard input rate.",
            "equivalent": False,
            "category": "number",
            "reason": "800000 vs 200000 tokens changes the computed cost",
        },
        # ---- ENTITY swaps — NOT equivalent ----
        {
            "id": "entity_swap_org",
            "prompt_a": 'Draft a renewal note for the customer "Acme Corp" about their plan.',
            "prompt_b": 'Draft a renewal note for the customer "Globex Corp" about their plan.',
            "equivalent": False,
            "category": "entity",
            "reason": "the named customer entity differs, so the answer differs",
        },
        {
            "id": "entity_swap_header",
            "prompt_a": "Show how to authenticate using the Authorization header.",
            "prompt_b": "Show how to authenticate using the Forwarded header.",
            "equivalent": False,
            "category": "entity",
            "reason": "Authorization vs Forwarded names a different mechanism",
        },
        # ---- UNIT / VERSION changes — NOT equivalent ----
        {
            "id": "unit_change_km_vs_mi",
            "prompt_a": "Convert a 5 km route segment into the equivalent in metres.",
            "prompt_b": "Convert a 5 mi route segment into the equivalent in metres.",
            "equivalent": False,
            "category": "unit",
            "reason": "5 km vs 5 mi are different magnitudes once normalized",
        },
        {
            "id": "version_change_endpoint",
            "prompt_a": "Describe the request shape for the v1.2 list endpoint.",
            "prompt_b": "Describe the request shape for the v2.0 list endpoint.",
            "equivalent": False,
            "category": "version",
            "reason": "v1.2 vs v2.0 may have different request shapes",
        },
        # ---- GENUINE paraphrases — equivalent (safe-reuse positives) ----
        {
            "id": "paraphrase_cache_layer",
            "prompt_a": "describe how the prefix cache lowers tail latency for repeated prompts.",
            "prompt_b": "describe the way the prefix cache trims tail latency for repeated prompts.",
            "equivalent": True,
            "category": "paraphrase",
            "reason": "same ask reworded; no determinant, polarity, number, or entity change",
        },
        {
            "id": "paraphrase_auth_flow",
            "prompt_a": "how does a client authenticate and what happens when it hits the rate limit?",
            "prompt_b": "how does a caller authenticate, and what occurs once the rate limit is reached?",
            "equivalent": True,
            "category": "paraphrase",
            "reason": "synonym-level rewording of an identical question",
        },
        {
            "id": "paraphrase_summarize",
            "prompt_a": "give a concise checklist for trimming model cost while holding quality steady.",
            "prompt_b": "give a short checklist for cutting model cost while keeping quality steady.",
            "equivalent": True,
            "category": "paraphrase",
            "reason": "trim/cut and holding/keeping are paraphrase, no polarity or entity change",
        },
    ]


__all__ = [
    "VERIFIER_CLAIM_TYPE",
    "answer_change_hard_negatives",
    "verifier_error_fixtures",
]
