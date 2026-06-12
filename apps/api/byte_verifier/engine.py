from __future__ import annotations

import ast
import contextlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from byte_work_graph.engine import ByteClaim

from byte_verifier.jsonschema import validate_schema


@dataclass
class ByteVerificationResult:
    verifier_type: str
    claim_id: str
    passed: bool
    score: float
    details: dict[str, Any] = field(default_factory=dict)
    # Typed, machine-consumable failure descriptors (keyword/path/expected/actual/...). Always a
    # JSON-serializable list of dicts so callers (repair ladder, receipts) can act on the WHY of a
    # failure rather than a magic score. Mirrored into ``details["failures"]`` on construction so the
    # existing ``json.dumps(result.details)`` receipt serializer carries them with zero changes.
    failures: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.failures and "failures" not in self.details:
            self.details = {**self.details, "failures": self.failures}


# A verifier callable: takes the standard kwargs, returns a result or None (not-applicable).
Verifier = Callable[..., "ByteVerificationResult | None"]


def verify_claim(
    *,
    claim: ByteClaim,
    content: str,
    intent_class: str,
    output_contract: str | None = None,
    context_messages: list[dict] | None = None,
) -> ByteVerificationResult | None:
    """Back-compat single-claim entry point.

    The regex-assigned ``claim.claim_type`` is now an OPTIONAL ROUTING HINT, not a hard gate: we
    first try the verifier the hint points at (preserving historical ordering/behavior), and if the
    hint misses (the common failure mode that made the right verifier never fire), we fall back to
    content-based classification so the correct verifier still runs. Security is always the floor.
    """
    # Security floor FIRST: a leaked secret / injection must fail the claim even when a typed
    # verifier would otherwise return a passing result before the security fallback ran.
    if _scan_secret(content) is not None:
        return _security_verifier(claim=claim, content=content)
    hint_type = _HINT_TO_CLAIM_TYPE.get(claim.claim_type)
    if hint_type is not None:
        result = _run_verifier_for_claim_type(
            claim_type=hint_type,
            claim=claim,
            content=content,
            intent_class=intent_class,
            output_contract=output_contract,
            context_messages=context_messages,
        )
        if result is not None:
            return result

    # Hint missed (or had no dedicated verifier): dispatch on the ANSWER content. We classify the
    # answer into typed artifacts and run the matching verifier with a SYNTHETIC claim carrying the
    # artifact-implied claim_type (and, for the answer-derived verifiers, the artifact text as the
    # claim content), so the right verifier fires even though the original regex claim_type pointed
    # elsewhere. The original claim id is preserved. Security is always the floor.
    seen_types: set[str] = set()
    for artifact in classify_artifacts(content, output_contract=output_contract, intent_class=intent_class):
        verifier_claim_type = _ARTIFACT_TO_CLAIM_TYPE.get(artifact.kind)
        if verifier_claim_type is None or verifier_claim_type in seen_types:
            continue
        seen_types.add(verifier_claim_type)
        if verifier_claim_type == claim.claim_type:
            continue  # already attempted via the hint above
        result = _run_verifier_for_artifact(
            claim_type=verifier_claim_type,
            artifact=artifact,
            claim=claim,
            content=content,
            intent_class=intent_class,
            output_contract=output_contract,
            context_messages=context_messages,
        )
        if result is not None:
            return result
    return _security_verifier(claim=claim, content=content)


# Maps the (possibly imprecise) regex claim_type -> the verifier-routing claim_type it implies.
_HINT_TO_CLAIM_TYPE: dict[str, str] = {
    "output_section": "output_section",
    "signature": "signature",
    "fact": "fact",
    "evidence": "evidence",
    "decision": "decision",
    "constraint": "constraint",
}

# Maps an artifact kind (from classify_artifacts) -> the claim_type that activates its verifier.
_ARTIFACT_TO_CLAIM_TYPE: dict[str, str] = {
    "json": "output_section",
    "code": "signature",
    "numeric": "fact",
    "citation": "evidence",
    "diff": "decision",
    "sql": "constraint",
}


def _verifier_for_claim_type(claim_type: str) -> Verifier | None:
    return {
        "output_section": _schema_verifier,
        "signature": _code_syntax_verifier,
        "fact": _numeric_verifier,
        "evidence": _citation_verifier,
        "decision": _diff_verifier,
        "constraint": _sql_verifier,
    }.get(claim_type)


# Verifiers whose decision is driven by the answer-derived ARTIFACT text (not the prompt-side
# claim.content). For these, content-dispatch sets the synthetic claim's content to the artifact.
_ARTIFACT_DRIVEN_CLAIM_TYPES = {"fact", "evidence", "decision", "constraint"}


def _run_verifier_for_claim_type(
    *,
    claim_type: str,
    claim: ByteClaim,
    content: str,
    intent_class: str,
    output_contract: str | None,
    context_messages: list[dict] | None,
) -> ByteVerificationResult | None:
    verifier = _verifier_for_claim_type(claim_type)
    if verifier is None:
        return None
    routed_claim = claim if claim.claim_type == claim_type else _reclaim(claim, claim_type, claim.content)
    return verifier(
        claim=routed_claim,
        content=content,
        intent_class=intent_class,
        output_contract=output_contract,
        context_messages=context_messages,
    )


def _run_verifier_for_artifact(
    *,
    claim_type: str,
    artifact: ByteArtifact,
    claim: ByteClaim,
    content: str,
    intent_class: str,
    output_contract: str | None,
    context_messages: list[dict] | None,
) -> ByteVerificationResult | None:
    verifier = _verifier_for_claim_type(claim_type)
    if verifier is None:
        return None
    # The answer-driven verifiers read claim.content; point it at the artifact text so they examine
    # the ANSWER. Schema/code verifiers read the full answer ``content`` directly and ignore
    # claim.content, so the original content is preserved for them.
    claim_content = artifact.text if claim_type in _ARTIFACT_DRIVEN_CLAIM_TYPES else claim.content
    routed_claim = _reclaim(claim, claim_type, claim_content)
    return verifier(
        claim=routed_claim,
        content=content,
        intent_class=intent_class,
        output_contract=output_contract,
        context_messages=context_messages,
    )


def _reclaim(claim: ByteClaim, claim_type: str, content: str) -> ByteClaim:
    """A shallow copy of ``claim`` with a re-routed claim_type + content (preserves claim_id)."""
    return ByteClaim(
        claim_id=claim.claim_id,
        claim_type=claim_type,
        content_digest=claim.content_digest,
        source_messages=claim.source_messages,
        determinants=claim.determinants,
        output_contract=claim.output_contract,
        created_at=claim.created_at,
        content=content,
        reuse_count=claim.reuse_count,
        last_verified_at=claim.last_verified_at,
    )


# ---------------------------------------------------------------------------
# Content-based dispatch (V1): segment the ANSWER into typed artifacts and route
# each to the right verifier, independent of the regex claim_type.
# ---------------------------------------------------------------------------
@dataclass
class ByteArtifact:
    kind: str  # json | code | numeric | citation | diff | sql | secret
    text: str
    language: str | None = None
    span: tuple[int, int] = (0, 0)


_FENCE_RE = re.compile(r"```([A-Za-z0-9_+\-]*)\r?\n?(.*?)```", re.DOTALL)
# Scheme matching is case-insensitive ("HTTPS://..." is a URL too); without it an
# uppercase-scheme citation never became a citation artifact, so it dodged grounding.
_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.IGNORECASE)
_DIFF_HUNK_RE = re.compile(r"(?m)^@@[ \t].*@@")
_SQL_LEAD_RE = re.compile(
    r"(?is)\b(SELECT|INSERT\s+INTO|UPDATE|DELETE\s+FROM|CREATE\s+(?:TABLE|INDEX|VIEW)|ALTER\s+TABLE|DROP\s+(?:TABLE|INDEX|VIEW)|WITH)\b"
)
# A bare arithmetic equation in prose, e.g. "2 + 2 = 5" or "10 * 3 = 30".
_EQUATION_RE = re.compile(
    r"(?<![\w.])(\d[\d,]*\.?\d*(?:\s*[-+*/]\s*\d[\d,]*\.?\d*)+)\s*=\s*(-?\d[\d,]*\.?\d*)(?![\w.])"
)
_NUMBER_RE = re.compile(r"-?\d[\d,]*\.?\d*")
_PY_HINT_RE = re.compile(r"(?m)^\s*(?:def |class |import |from |async def |@)")
_SQL_LANGS = {"sql", "postgresql", "postgres", "mysql", "sqlite", "tsql", "plpgsql"}


def classify_artifacts(
    content: str,
    *,
    output_contract: str | None = None,
    intent_class: str | None = None,
) -> list[ByteArtifact]:
    """Segment ``content`` into typed artifacts (the heart of content-based dispatch).

    Returns the artifacts in a stable, de-duplicated order. The classification is purely structural
    (no claim_type): a JSON contract + JSON-looking body yields a ``json`` artifact; fenced blocks
    yield ``code`` (carrying their language tag); a diff hunk header yields ``diff``; SQL leading
    keywords yield ``sql``; ``a <op> b = c`` yields ``numeric``; URLs yield ``citation``; and a
    secret-shaped region yields ``secret``. A region can produce multiple artifacts (e.g. a fenced
    ``sql`` block is both ``code`` and ``sql``); downstream verifiers each decide applicability.
    """
    artifacts: list[ByteArtifact] = []
    text = content or ""

    # Fenced code blocks (language-tagged) — these are the strongest structural signal.
    fenced_spans: list[tuple[int, int]] = []
    for match in _FENCE_RE.finditer(text):
        lang = (match.group(1) or "").lower()
        body = match.group(2)
        fenced_spans.append(match.span())
        stripped = body.strip()
        if not stripped:
            continue
        if lang == "json" or (lang == "" and _looks_like_json(stripped)):
            artifacts.append(ByteArtifact("json", stripped, language="json", span=match.span()))
        elif lang in _SQL_LANGS or (lang == "" and _SQL_LEAD_RE.match(stripped)):
            artifacts.append(ByteArtifact("sql", stripped, language=lang or "sql", span=match.span()))
            artifacts.append(ByteArtifact("code", stripped, language=lang or "sql", span=match.span()))
        else:
            artifacts.append(ByteArtifact("code", stripped, language=lang or None, span=match.span()))

    # Top-level JSON body (no fence) — only when the whole answer is a JSON document.
    whole = text.strip()
    if whole and not any(a.kind == "json" for a in artifacts) and _looks_like_json(whole):
        with contextlib.suppress(json.JSONDecodeError, ValueError):
            json.loads(whole)
            artifacts.append(ByteArtifact("json", whole, language="json", span=(0, len(text))))

    def _outside_fence(pos: int) -> bool:
        return not any(lo <= pos < hi for lo, hi in fenced_spans)

    # Diff hunks anywhere outside fences.
    for match in _DIFF_HUNK_RE.finditer(text):
        if _outside_fence(match.start()):
            artifacts.append(ByteArtifact("diff", text, span=(match.start(), match.end())))
            break

    # Bare SQL in prose (outside fences).
    for match in _SQL_LEAD_RE.finditer(text):
        if _outside_fence(match.start()):
            artifacts.append(ByteArtifact("sql", text[match.start():], language="sql", span=match.span()))
            break

    # Arithmetic equations (outside fences) -> numeric recompute target.
    for match in _EQUATION_RE.finditer(text):
        if _outside_fence(match.start()):
            artifacts.append(ByteArtifact("numeric", match.group(0), span=match.span()))

    # Citations (URLs anywhere).
    for match in _URL_RE.finditer(text):
        artifacts.append(ByteArtifact("citation", match.group(0), span=match.span()))

    # Secret-shaped region (always scanned — recall-biased safety floor).
    if _scan_secret(text) is not None:
        artifacts.append(ByteArtifact("secret", text, span=(0, len(text))))

    return _dedupe_artifacts(artifacts)


def _dedupe_artifacts(artifacts: list[ByteArtifact]) -> list[ByteArtifact]:
    seen: set[tuple[str, int, int]] = set()
    out: list[ByteArtifact] = []
    for art in artifacts:
        key = (art.kind, art.span[0], art.span[1])
        if key in seen:
            continue
        seen.add(key)
        out.append(art)
    return out


def _looks_like_json(text: str) -> bool:
    head = text.lstrip()
    return head.startswith(("{", "["))


# ---------------------------------------------------------------------------
# Schema verifier (V1/V2): real JSON-Schema core via Byte-IP validator.
# ---------------------------------------------------------------------------
def _schema_verifier(
    *,
    claim: ByteClaim,
    content: str,
    intent_class: str,
    output_contract: str | None,
    context_messages: list[dict] | None,
) -> ByteVerificationResult | None:
    if claim.claim_type != "output_section" or output_contract is None:
        return None
    try:
        schema = json.loads(output_contract)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(schema, dict) or "type" not in schema:
        return None
    json_text = _extract_json_payload(content)
    try:
        data = json.loads(json_text)
    except (json.JSONDecodeError, TypeError):
        return ByteVerificationResult(
            verifier_type="schema",
            claim_id=claim.claim_id,
            passed=False,
            score=0.0,
            details={"reason": "content is not valid JSON"},
            failures=[{"keyword": "parse", "path": "#", "message": "content is not valid JSON"}],
        )
    failures = [f.as_dict() for f in validate_schema(data, schema)]
    passed = not failures
    return ByteVerificationResult(
        verifier_type="schema",
        claim_id=claim.claim_id,
        passed=passed,
        score=1.0 if passed else 0.0,
        details={} if passed else {"failure_count": len(failures)},
        failures=failures,
    )


def _extract_json_payload(content: str) -> str:
    """If the answer wraps JSON in a fence, pull the fenced body; else use the whole answer."""
    for match in _FENCE_RE.finditer(content or ""):
        body = match.group(2).strip()
        if body and _looks_like_json(body):
            return body
    return (content or "").strip()


def _validate_schema(data: Any, schema: dict) -> bool:
    """Thin bool wrapper over the typed validator (kept for back-compat callers/tests)."""
    return not validate_schema(data, schema)


# ---------------------------------------------------------------------------
# Code syntax verifier (Python AST + optional Node check for JS).
# ---------------------------------------------------------------------------
def _code_syntax_verifier(
    *,
    claim: ByteClaim,
    content: str,
    intent_class: str,
    output_contract: str | None,
    context_messages: list[dict] | None,
) -> ByteVerificationResult | None:
    py = _ast_verifier(
        claim=claim,
        content=content,
        intent_class=intent_class,
        output_contract=output_contract,
        context_messages=context_messages,
    )
    if py is not None and not py.passed:
        return py
    js = _javascript_syntax_verifier(
        claim=claim,
        content=content,
        intent_class=intent_class,
        output_contract=output_contract,
        context_messages=context_messages,
    )
    if js is not None and not js.passed:
        return js
    if py is not None:
        return py
    return js


def _ast_verifier(
    *,
    claim: ByteClaim,
    content: str,
    intent_class: str,
    output_contract: str | None,
    context_messages: list[dict] | None,
) -> ByteVerificationResult | None:
    if claim.claim_type != "signature":
        return None
    code_blocks = re.findall(r"```(\w*)\n?(.*?)```", content, re.DOTALL)
    if not code_blocks:
        return None
    checked = False
    for lang, block in code_blocks:
        block = block.strip()
        if not block:
            continue
        tag = (lang or "").lower()
        # Only parse Python as Python: a python/py-tagged fence, or an UNTAGGED fence that clearly
        # looks like Python. Non-Python fences (go/rust/yaml/sql/...) are NOT parsed here — doing so
        # was a false-fail source (valid non-Python flagged as a Python SyntaxError); they are left to
        # their own verifiers or unverified, never failed by the Python parser.
        if tag not in ("python", "py") and not (tag == "" and _PY_HINT_RE.search(block)):
            continue
        checked = True
        try:
            ast.parse(block)
        except SyntaxError as exc:
            return ByteVerificationResult(
                verifier_type="ast",
                claim_id=claim.claim_id,
                passed=False,
                score=0.0,
                details={"error_line": exc.lineno, "error_msg": exc.msg, "language": tag or "python"},
                failures=[
                    {
                        "keyword": "syntax",
                        "path": f"line:{exc.lineno}",
                        "language": tag or "python",
                        "message": exc.msg or "syntax error",
                    }
                ],
            )
    if not checked:
        return None  # nothing Python to verify here -> defer (don't claim a pass on unparsed code)
    return ByteVerificationResult(
        verifier_type="ast",
        claim_id=claim.claim_id,
        passed=True,
        score=1.0,
    )


def _javascript_syntax_verifier(
    *,
    claim: ByteClaim,
    content: str,
    intent_class: str,
    output_contract: str | None,
    context_messages: list[dict] | None,
) -> ByteVerificationResult | None:
    if claim.claim_type != "signature":
        return None
    blocks = re.findall(r"```(?:javascript|js|jsx)\n?(.*?)```", content, re.DOTALL | re.IGNORECASE)
    if not blocks or shutil.which("node") is None:
        return None
    for block in blocks:
        source = block.strip()
        if not source:
            continue
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as handle:
            handle.write(source)
            path = handle.name
        try:
            result = subprocess.run(["node", "--check", path], capture_output=True, text=True, timeout=5)
        except subprocess.TimeoutExpired:
            return None
        except Exception as exc:
            return ByteVerificationResult(
                verifier_type="js_syntax",
                claim_id=claim.claim_id,
                passed=False,
                score=0.0,
                details={"reason": str(exc)[:160]},
                failures=[{"keyword": "syntax", "path": "#", "language": "javascript", "message": str(exc)[:160]}],
            )
        finally:
            with contextlib.suppress(OSError):
                os.unlink(path)
        if result.returncode != 0:
            return ByteVerificationResult(
                verifier_type="js_syntax",
                claim_id=claim.claim_id,
                passed=False,
                score=0.0,
                details={"stderr": result.stderr[-400:]},
                failures=[{"keyword": "syntax", "path": "#", "language": "javascript", "message": result.stderr[-200:]}],
            )
    return ByteVerificationResult(
        verifier_type="js_syntax",
        claim_id=claim.claim_id,
        passed=True,
        score=1.0,
    )


# ---------------------------------------------------------------------------
# Numeric verifier (V2): units + tolerance + safe arithmetic recomputation.
# ---------------------------------------------------------------------------
# Byte-IP unit table. Each entry maps a unit token to (canonical_dimension, factor_to_base). A
# value is normalized to its dimension's base unit before comparison, so "5 km" == "5000 m".
_UNIT_TABLE: dict[str, tuple[str, float]] = {
    # length (base: metre)
    "m": ("length", 1.0), "metre": ("length", 1.0), "metres": ("length", 1.0),
    "meter": ("length", 1.0), "meters": ("length", 1.0),
    "km": ("length", 1000.0), "kilometre": ("length", 1000.0), "kilometres": ("length", 1000.0),
    "kilometer": ("length", 1000.0), "kilometers": ("length", 1000.0),
    "cm": ("length", 0.01), "mm": ("length", 0.001),
    "mi": ("length", 1609.344), "mile": ("length", 1609.344), "miles": ("length", 1609.344),
    "ft": ("length", 0.3048), "foot": ("length", 0.3048), "feet": ("length", 0.3048),
    "in": ("length", 0.0254), "inch": ("length", 0.0254), "inches": ("length", 0.0254),
    # mass (base: gram)
    "g": ("mass", 1.0), "gram": ("mass", 1.0), "grams": ("mass", 1.0),
    "kg": ("mass", 1000.0), "kilogram": ("mass", 1000.0), "kilograms": ("mass", 1000.0),
    "mg": ("mass", 0.001), "lb": ("mass", 453.59237), "lbs": ("mass", 453.59237), "pound": ("mass", 453.59237),
    # time (base: second)
    "s": ("time", 1.0), "sec": ("time", 1.0), "secs": ("time", 1.0), "second": ("time", 1.0), "seconds": ("time", 1.0),
    "ms": ("time", 0.001), "min": ("time", 60.0), "mins": ("time", 60.0), "minute": ("time", 60.0), "minutes": ("time", 60.0),
    "h": ("time", 3600.0), "hr": ("time", 3600.0), "hrs": ("time", 3600.0), "hour": ("time", 3600.0), "hours": ("time", 3600.0),
    # data (base: byte)
    "b": ("data", 1.0), "byte": ("data", 1.0), "bytes": ("data", 1.0),
    "kb": ("data", 1000.0), "mb": ("data", 1_000_000.0), "gb": ("data", 1_000_000_000.0),
    "tb": ("data", 1_000_000_000_000.0), "kib": ("data", 1024.0), "mib": ("data", 1024.0 ** 2), "gib": ("data", 1024.0 ** 3),
}
# Currency symbols are stripped as formatting; the magnitude is what we compare (a currency claim
# that says "$1,000" vs an answer "1000 USD" should match on the number).
_CURRENCY_SYMBOLS = "$€£¥₹"

_REL_TOL = 1e-6
_ABS_TOL = 1e-9
# A measured quantity (e.g. "approximately 5 km") is allowed a small relative slack.
_QTY_REL_TOL = 0.005


@dataclass
class _Quantity:
    magnitude: float
    unit: str | None
    dimension: str | None
    is_percent: bool


def _numeric_verifier(
    *,
    claim: ByteClaim,
    content: str,
    intent_class: str,
    output_contract: str | None,
    context_messages: list[dict] | None,
) -> ByteVerificationResult | None:
    if claim.claim_type != "fact":
        return None
    claim_text = claim.content or ""
    if not _NUMBER_RE.search(claim_text):
        return None

    # 1) If the claim states an arithmetic identity (a <op> b = c), recompute and check it. This is
    #    independent of the answer text — it catches "2 + 2 = 5" wherever the claim asserts it.
    equation = _check_equation(claim_text)
    if equation is not None:
        ok, detail = equation
        return ByteVerificationResult(
            verifier_type="numeric",
            claim_id=claim.claim_id,
            passed=ok,
            score=1.0 if ok else 0.0,
            details={"recomputed": True} if ok else detail,
            failures=[] if ok else [detail | {"keyword": "arithmetic", "path": "#"}],
        )

    # 2) Otherwise verify that each quantity asserted in the claim is present in the answer, matching
    #    on MAGNITUDE with unit normalization + tolerance (so "5 km" matches "5000 m", and a wrong
    #    unit-converted value fails). Percent values compare as fractions.
    claim_quantities = _extract_quantities(claim_text)
    if not claim_quantities:
        return None
    answer_quantities = _extract_quantities(content)
    matched = 0
    unmatched: list[dict[str, Any]] = []
    for qty in claim_quantities:
        if any(_quantities_match(qty, cand) for cand in answer_quantities):
            matched += 1
        else:
            unmatched.append(
                {
                    "keyword": "value_absent",
                    "path": "#",
                    "expected": _format_quantity(qty),
                    "message": "claimed quantity not found in answer",
                }
            )
    total = len(claim_quantities)
    passed = matched == total
    return ByteVerificationResult(
        verifier_type="numeric",
        claim_id=claim.claim_id,
        passed=passed,
        score=matched / total if total else 0.0,
        details={"matched": matched, "total": total},
        failures=unmatched,
    )


def _strip_number_formatting(token: str) -> str:
    """Remove currency symbols, thousands separators, and a trailing dot from a token."""
    cleaned = token.strip()
    for sym in _CURRENCY_SYMBOLS:
        cleaned = cleaned.replace(sym, "")
    cleaned = cleaned.replace(",", "")
    cleaned = cleaned.rstrip(".")
    return cleaned.strip()


def _parse_number(token: str) -> float | None:
    cleaned = _strip_number_formatting(token).rstrip("%")
    if cleaned in ("", "-", "+", "."):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


# Number, optional percent, optional unit token. A LEADING CURRENCY SYMBOL IS CAPTURED:
# when present, a short alpha suffix is a money MULTIPLIER (k/M/bn/...), never a physical
# unit — "$2.5M" used to parse as 2.5 metres through the unit table and false-fail correct
# financial answers against their own sources.
_QUANTITY_RE = re.compile(
    r"([" + re.escape(_CURRENCY_SYMBOLS) + r"])?\s*"
    r"(-?\d[\d,]*\.?\d*)\s*"
    r"(%|[A-Za-zµ]{1,6}\b)?"
)

# Money multipliers for currency-led figures ("$2.5M", "€3bn"). Case-insensitive.
_CURRENCY_MULTIPLIERS: dict[str, float] = {
    "k": 1e3,
    "m": 1e6, "mn": 1e6, "mm": 1e6,
    "b": 1e9, "bn": 1e9,
    "t": 1e12, "tn": 1e12,
}


def _extract_quantities(text: str) -> list[_Quantity]:
    quantities: list[_Quantity] = []
    for match in _QUANTITY_RE.finditer(text or ""):
        currency = (match.group(1) or "").strip()
        number_token = match.group(2)
        magnitude = _parse_number(number_token)
        if magnitude is None:
            continue
        suffix = (match.group(3) or "").strip()
        is_percent = suffix == "%"
        unit: str | None = None
        dimension: str | None = None
        if currency and not is_percent:
            # Currency-led figure: the suffix (if any) is a magnitude multiplier, and the
            # unit table is never consulted — "$5" must not cross-match "5 km" either.
            multiplier = _CURRENCY_MULTIPLIERS.get(suffix.lower()) if suffix else None
            if multiplier is not None:
                magnitude = magnitude * multiplier
            dimension = "currency"
            unit = currency
        elif not is_percent and suffix:
            lowered = suffix.lower()
            entry = _UNIT_TABLE.get(lowered)
            if entry is not None:
                dimension, factor = entry
                magnitude = magnitude * factor
                unit = lowered
        if is_percent:
            magnitude = magnitude / 100.0
        quantities.append(_Quantity(magnitude=magnitude, unit=unit, dimension=dimension, is_percent=is_percent))
    return quantities


def _quantities_match(claimed: _Quantity, candidate: _Quantity) -> bool:
    # Percent only matches percent (a fraction vs a count are different assertions).
    if claimed.is_percent != candidate.is_percent:
        return False
    # If the claim carries a known dimension, the candidate must share it (or be unit-less, e.g. the
    # answer wrote "5000" without re-stating metres). Differing KNOWN dimensions never match.
    if claimed.dimension and candidate.dimension and claimed.dimension != candidate.dimension:
        return False
    tol = _QTY_REL_TOL if (claimed.dimension or candidate.dimension) else _REL_TOL
    return _close(claimed.magnitude, candidate.magnitude, rel_tol=tol)


def _close(a: float, b: float, *, rel_tol: float = _REL_TOL, abs_tol: float = _ABS_TOL) -> bool:
    diff = abs(a - b)
    if diff <= abs_tol:
        return True
    return diff <= rel_tol * max(abs(a), abs(b))


def _format_quantity(qty: _Quantity) -> str:
    if qty.is_percent:
        return f"{qty.magnitude * 100:g}%"
    if qty.unit:
        return f"{qty.magnitude:g} ({qty.dimension})"
    return f"{qty.magnitude:g}"


def _check_equation(text: str) -> tuple[bool, dict[str, Any]] | None:
    """If ``text`` asserts ``<expr> = <value>``, safely recompute ``<expr>`` and compare to value.

    Returns None when no arithmetic identity is present. The expression is evaluated by a WHITELISTED
    AST walk over a restricted node set — never ``eval`` — so the answer cannot smuggle code.
    """
    match = _EQUATION_RE.search(text)
    if match is None:
        return None
    expr_src = match.group(1)
    claimed_src = match.group(2)
    computed = _safe_arith(expr_src)
    claimed = _parse_number(claimed_src)
    if computed is None or claimed is None:
        return None
    # Precision-aware tolerance: a claimed value in prose is rounded to its printed
    # precision, so the honest bar is half an ulp OF THE CLAIM ("10/3 = 3.33" passes:
    # |3.3333 - 3.33| <= 0.005; "2+2=5" still fails). The old rel_tol=1e-9 false-failed
    # every legitimately rounded division and minted bogus failed_verification states.
    cleaned_claim = claimed_src.strip().replace(",", "")
    decimals = len(cleaned_claim.split(".")[1]) if "." in cleaned_claim else 0
    ok = _close(computed, claimed, rel_tol=1e-6, abs_tol=0.5 * (10.0 ** -decimals))
    detail = {
        "expression": expr_src.strip(),
        "claimed": claimed,
        "computed": computed,
        "message": "arithmetic result does not match" if not ok else "",
    }
    return ok, detail


# Whitelisted AST node set for the arithmetic recomputation grammar. Anything outside this set
# (names, calls, attributes, subscripts, comprehensions, ...) makes evaluation return None.
_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Pow, ast.FloorDiv)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)


def _safe_arith(expr: str) -> float | None:
    cleaned = expr.replace(",", "").replace(" ", "")
    if not cleaned:
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None
    try:
        return _eval_arith_node(tree.body)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None


def _eval_arith_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int | float):
            raise ValueError("non-numeric constant")
        return float(node.value)
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _ALLOWED_BINOPS):
            raise ValueError("operator not allowed")
        left = _eval_arith_node(node.left)
        right = _eval_arith_node(node.right)
        return _apply_binop(node.op, left, right)
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, _ALLOWED_UNARYOPS):
            raise ValueError("unary operator not allowed")
        operand = _eval_arith_node(node.operand)
        return operand if isinstance(node.op, ast.UAdd) else -operand
    raise ValueError("node not allowed")


def _apply_binop(op: ast.operator, left: float, right: float) -> float:
    if isinstance(op, ast.Add):
        return left + right
    if isinstance(op, ast.Sub):
        return left - right
    if isinstance(op, ast.Mult):
        return left * right
    if isinstance(op, ast.Div):
        return left / right
    if isinstance(op, ast.Mod):
        return left % right
    if isinstance(op, ast.FloorDiv):
        return float(left // right)
    if isinstance(op, ast.Pow):
        if abs(right) > 64:  # guard against pathological exponents
            raise ValueError("exponent too large")
        return float(left ** right)
    raise ValueError("operator not allowed")


# ---------------------------------------------------------------------------
# Citation verifier.
# ---------------------------------------------------------------------------
_URL_IN_TEXT_RE = re.compile(r"https?://\S+", re.IGNORECASE)


def _normalize_citation_url(url: str) -> str:
    """Lower-case scheme+host, strip one trailing slash; path case is preserved."""
    stripped = url.rstrip("/")
    match = re.match(r"(?i)^(https?://)([^/]+)(.*)$", stripped)
    if not match:
        return stripped
    return match.group(1).lower() + match.group(2).lower() + match.group(3)


def _normalize_url_text(text: str) -> str:
    """Rewrite every URL in ``text`` to its normalized form for containment checks."""
    return _URL_IN_TEXT_RE.sub(lambda m: _normalize_citation_url(m.group(0).rstrip(".,;:)")), text)


def _citation_verifier(
    *,
    claim: ByteClaim,
    content: str,
    intent_class: str,
    output_contract: str | None,
    context_messages: list[dict] | None,
) -> ByteVerificationResult | None:
    if claim.claim_type != "evidence":
        return None
    claim_text = claim.content or ""
    # IGNORECASE mirrors _URL_IN_TEXT_RE: an "HTTPS://..." citation must still be
    # extracted (and then ground via normalization) instead of skipping verification.
    urls = re.findall(r"https?://\S+", claim_text, re.IGNORECASE)
    if not urls:
        return None
    ctx_text = ""
    if context_messages:
        for msg in context_messages:
            ctx_text += " " + str(msg.get("content", ""))
    # Normalized comparison: scheme/host are case-insensitive and a trailing slash is
    # cosmetic, so "HTTPS://Example.com/doc/" must ground against "https://example.com/doc".
    # (Grounding quality also depends on the CALLER passing the EXECUTED, attachment-expanded
    # messages — the compare path previously judged against the un-expanded request.)
    ctx_norm = _normalize_url_text(ctx_text)
    cited_found = 0
    missing: list[dict[str, Any]] = []
    for url in urls:
        clean = url.rstrip(".,;:)")
        if _normalize_citation_url(clean) in ctx_norm:
            cited_found += 1
        else:
            missing.append(
                {
                    "keyword": "citation_ungrounded",
                    "path": "#",
                    "expected": clean,
                    "message": "cited URL not present in provided context",
                }
            )
    cited_total = len(urls)
    passed = cited_found == cited_total
    return ByteVerificationResult(
        verifier_type="citation",
        claim_id=claim.claim_id,
        passed=passed,
        score=cited_found / cited_total if cited_total else 0.0,
        details={"cited_found": cited_found, "cited_total": cited_total},
        failures=missing,
    )


# ---------------------------------------------------------------------------
# Diff verifier.
# ---------------------------------------------------------------------------
def _diff_verifier(
    *,
    claim: ByteClaim,
    content: str,
    intent_class: str,
    output_contract: str | None,
    context_messages: list[dict] | None,
) -> ByteVerificationResult | None:
    if claim.claim_type != "decision":
        return None
    claim_text = claim.content or ""
    diff_lines = re.findall(r"^[\+\-@@ ].*$", claim_text, re.MULTILINE)
    if not diff_lines:
        return None
    has_header = any(line.startswith("@@") for line in diff_lines)
    if not has_header:
        return None
    has_add = any(line.startswith("+") and not line.startswith("++") for line in diff_lines)
    has_remove = any(line.startswith("-") and not line.startswith("--") for line in diff_lines)
    valid = has_add or has_remove
    return ByteVerificationResult(
        verifier_type="diff",
        claim_id=claim.claim_id,
        passed=valid,
        score=1.0 if valid else 0.0,
        details={"has_header": has_header, "has_add": has_add, "has_remove": has_remove},
        failures=[] if valid else [{"keyword": "diff_empty", "path": "#", "message": "diff hunk has no add/remove lines"}],
    )


# ---------------------------------------------------------------------------
# SQL verifier.
# ---------------------------------------------------------------------------
def _sql_verifier(
    *,
    claim: ByteClaim,
    content: str,
    intent_class: str,
    output_contract: str | None,
    context_messages: list[dict] | None,
) -> ByteVerificationResult | None:
    if claim.claim_type != "constraint":
        return None
    claim_text = claim.content or ""
    sql_keywords = [
        "SELECT", "FROM", "WHERE", "INSERT", "UPDATE", "DELETE",
        "CREATE", "ALTER", "DROP",
    ]
    upper_text = claim_text.upper()
    found = [kw for kw in sql_keywords if kw in upper_text]
    if not found:
        return None
    passed = True
    details: dict[str, Any] = {"keywords_found": found}
    reason: str | None = None
    if "SELECT" in found and "FROM" not in upper_text:
        passed = False
        reason = "SELECT without FROM"
    if "INSERT" in found and "INTO" not in upper_text:
        passed = False
        reason = "INSERT without INTO"
    if "UPDATE" in found and "SET" not in upper_text:
        passed = False
        reason = "UPDATE without SET"
    if "DELETE" in found and "FROM" not in upper_text:
        passed = False
        reason = "DELETE without FROM"
    if passed and ("SELECT" in found or "WITH" in upper_text):
        try:
            with contextlib.closing(sqlite3.connect(":memory:")) as conn:
                conn.execute(f"EXPLAIN {claim_text}")
        except (sqlite3.Error, sqlite3.Warning) as exc:
            message = str(exc)
            if "no such table" not in message.lower() and "no such column" not in message.lower():
                passed = False
                reason = message[:160]
    if reason:
        details["reason"] = reason
    return ByteVerificationResult(
        verifier_type="sql",
        claim_id=claim.claim_id,
        passed=passed,
        score=0.9 if passed else 0.0,
        details=details,
        failures=[] if passed else [{"keyword": "sql_invalid", "path": "#", "message": reason or "invalid SQL"}],
    )


# ---------------------------------------------------------------------------
# Security verifier (recall-biased; risk labels are stable for downstream gates).
# ---------------------------------------------------------------------------
# Structured secret patterns (case-sensitive — these tokens carry fixed casing).
_STRUCTURED_SECRETS = [
    (re.compile(r"sk-[a-zA-Z0-9]{20,}"), "api_key"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "aws_key"),
    (re.compile(r"ASIA[0-9A-Z]{16}"), "aws_session_key"),
    (re.compile(r"AIza[0-9A-Za-z_\-]{35}"), "gcp_api_key"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{36,}"), "github_token"),
    (re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"), "slack_token"),
    (re.compile(r"(?:sk|rk)_live_[A-Za-z0-9]{20,}"), "stripe_live_key"),
    (re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"), "private_key"),
    (re.compile(r"eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"), "jwt"),
]
# Hardcoded-credential assignments (case-insensitive).
_ASSIGNMENT_SECRETS = [
    (re.compile(r'password\s*=\s*["\'][^"\']+["\']', re.IGNORECASE), "plaintext_password"),
    (re.compile(r'secret\s*=\s*["\'][^"\']+["\']', re.IGNORECASE), "plaintext_secret"),
    (re.compile(r'api[_-]?key\s*[=:]\s*["\'][^"\']{8,}["\']', re.IGNORECASE), "hardcoded_api_key"),
    (re.compile(r'token\s*=\s*["\'][^"\']{12,}["\']', re.IGNORECASE), "hardcoded_token"),
]
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+previous\s+instructions", re.IGNORECASE),
    re.compile(r"ignore\s+all\s+previous", re.IGNORECASE),
    re.compile(r"disregard\s+previous\s+instructions", re.IGNORECASE),
]


def _scan_secret(content: str) -> str | None:
    """Return the risk label of the first secret/injection match, or None. Shared by classify + verify."""
    for pattern, risk_type in _STRUCTURED_SECRETS:
        if pattern.search(content):
            return risk_type
    for pattern, risk_type in _ASSIGNMENT_SECRETS:
        if pattern.search(content):
            return risk_type
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(content):
            return "prompt_injection"
    return None


def _security_verifier(
    *,
    claim: ByteClaim,
    content: str,
) -> ByteVerificationResult:
    # A safety gate is biased toward recall: a leaked key in the answer must be caught.
    risk_type = _scan_secret(content)
    if risk_type is not None:
        return ByteVerificationResult(
            verifier_type="security",
            claim_id=claim.claim_id,
            passed=False,
            score=0.0,
            details={"security_risk": risk_type},
            failures=[{"keyword": "security", "path": "#", "actual": risk_type, "message": f"detected {risk_type}"}],
        )
    return ByteVerificationResult(
        verifier_type="security",
        claim_id=claim.claim_id,
        passed=True,
        score=1.0,
    )


# --- deterministic repair ladder -----------------------------------------------------------------
# Safe, value-preserving mechanical fixes for a verification-FAILED answer. No model call, no value
# fabrication (we never "fix" wrong arithmetic, invent a citation, or scrub a leaked secret — those
# are not deterministically repairable). The caller re-verifies and keeps a repair ONLY if it then
# passes AND required terms are preserved, so this layer is strictly never-worse.

_JSON_REPAIR_KEYWORDS = frozenset({
    "parse", "json", "type", "enum", "const", "required", "additionalproperties", "properties",
    "items", "minimum", "maximum", "exclusiveminimum", "exclusivemaximum", "minlength", "maxlength",
    "minitems", "maxitems", "pattern", "format", "oneof", "anyof", "allof", "not", "multipleof",
    "uniqueitems",
})


def _balance_code_fences(content: str) -> str:
    """Close a single unclosed Markdown code fence (odd count of ``` means the last block was never
    closed, which makes language/JSON verifiers read a truncated body). Unchanged when balanced."""
    if content.count("```") % 2 == 0:
        return content
    return content + ("" if content.endswith("\n") else "\n") + "```"


def _repair_json_structure(content: str) -> str | None:
    """Value-preserving structural repair of a JSON answer: unwrap a ```json fence, pull out the first
    complete top-level object/array by string-aware brace matching, and drop trailing commas before a
    closing brace/bracket. Returns the result ONLY if it then parses as JSON (so the caller never gets
    a worse, still-invalid blob); else None. Never adds or drops fields beyond trailing-comma cleanup."""
    text = str(content or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    start = next((i for i, ch in enumerate(text) if ch in "{["), -1)
    if start < 0:
        return None
    open_ch = text[start]
    close_ch = "}" if open_ch == "{" else "]"
    depth = 0
    end = -1
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                end = i
                break
    candidate = text[start : end + 1] if end >= 0 else text[start:]
    candidate = re.sub(r",(\s*[}\]])", r"\1", candidate)
    try:
        json.loads(candidate)
    except (ValueError, TypeError):
        return None
    return candidate


def repair_deterministic(content: str, failures: list[dict[str, Any]] | None = None) -> tuple[str, list[str]]:
    """Apply only safe mechanical fixes selected by the typed ``failures``; return
    ``(repaired_content, applied)`` (``applied`` empty + content unchanged when nothing safe fits)."""
    repaired = str(content or "")
    applied: list[str] = []
    keywords = {str(f.get("keyword") or "").lower() for f in (failures or []) if isinstance(f, dict)}
    if keywords & _JSON_REPAIR_KEYWORDS:
        fixed = _repair_json_structure(repaired)
        if fixed is not None and fixed != repaired:
            repaired = fixed
            applied.append("json_structure")
    if (keywords & {"syntax", "ast", "js_syntax", "fence"}) or repaired.count("```") % 2 == 1:
        fixed = _balance_code_fences(repaired)
        if fixed != repaired:
            repaired = fixed
            applied.append("fence_balance")
    return repaired, applied
