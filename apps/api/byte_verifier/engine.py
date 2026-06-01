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
from dataclasses import dataclass, field
from typing import Any

from byte_work_graph.engine import ByteClaim


@dataclass
class ByteVerificationResult:
    verifier_type: str
    claim_id: str
    passed: bool
    score: float
    details: dict[str, Any] = field(default_factory=dict)


def verify_claim(
    *,
    claim: ByteClaim,
    content: str,
    intent_class: str,
    output_contract: str | None = None,
    context_messages: list[dict] | None = None,
) -> ByteVerificationResult | None:
    verifiers = [
        _schema_verifier,
        _ast_verifier,
        _javascript_syntax_verifier,
        _numeric_verifier,
        _citation_verifier,
        _diff_verifier,
        _sql_verifier,
    ]
    for verifier in verifiers:
        result = verifier(
            claim=claim,
            content=content,
            intent_class=intent_class,
            output_contract=output_contract,
            context_messages=context_messages,
        )
        if result is not None:
            return result
    return _security_verifier(claim=claim, content=content)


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
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return ByteVerificationResult(
            verifier_type="schema",
            claim_id=claim.claim_id,
            passed=False,
            score=0.0,
            details={"reason": "content is not valid JSON"},
        )
    passed = _validate_schema(data, schema)
    return ByteVerificationResult(
        verifier_type="schema",
        claim_id=claim.claim_id,
        passed=passed,
        score=1.0 if passed else 0.0,
    )


def _validate_schema(data: Any, schema: dict) -> bool:
    schema_type = schema.get("type")
    if schema_type == "object":
        if not isinstance(data, dict):
            return False
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        for key in required:
            if key not in data:
                return False
        for key, prop_schema in properties.items():
            if key in data:
                if not _validate_schema(data[key], prop_schema):
                    return False
        return True
    if schema_type == "array":
        if not isinstance(data, list):
            return False
        items_schema = schema.get("items")
        if items_schema:
            return all(_validate_schema(item, items_schema) for item in data)
        return True
    if schema_type == "string":
        return isinstance(data, str)
    if schema_type == "number":
        return isinstance(data, int | float)
    if schema_type == "integer":
        return isinstance(data, int)
    if schema_type == "boolean":
        return isinstance(data, bool)
    return True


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
    py_hint = re.compile(r"(?m)^\s*(?:def |class |import |from |async def |@)")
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
        if tag not in ("python", "py") and not (tag == "" and py_hint.search(block)):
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
            )
    return ByteVerificationResult(
        verifier_type="js_syntax",
        claim_id=claim.claim_id,
        passed=True,
        score=1.0,
    )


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
    def normalize_number(value: str) -> str:
        normalized = value.strip().rstrip(".")
        if re.fullmatch(r"\d+", normalized):
            return str(int(normalized))
        return normalized

    claim_numbers = [normalize_number(value) for value in re.findall(r"\d+\.?\d*", claim_text)]
    if not claim_numbers:
        return None
    output_numbers = [normalize_number(value) for value in re.findall(r"\d+\.?\d*", content)]
    output_set = set(output_numbers)
    matched = sum(1 for n in claim_numbers if n in output_set)
    total = len(claim_numbers)
    passed = matched == total
    return ByteVerificationResult(
        verifier_type="numeric",
        claim_id=claim.claim_id,
        passed=passed,
        score=matched / total if total else 0.0,
        details={"matched": matched, "total": total},
    )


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
    urls = re.findall(r"https?://\S+", claim_text)
    if not urls:
        return None
    ctx_text = ""
    if context_messages:
        for msg in context_messages:
            ctx_text += " " + str(msg.get("content", ""))
    cited_found = 0
    for url in urls:
        clean = url.rstrip(".,;:)")
        if clean in ctx_text:
            cited_found += 1
    cited_total = len(urls)
    passed = cited_found == cited_total
    return ByteVerificationResult(
        verifier_type="citation",
        claim_id=claim.claim_id,
        passed=passed,
        score=cited_found / cited_total if cited_total else 0.0,
        details={"cited_found": cited_found, "cited_total": cited_total},
    )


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
    )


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
    if "SELECT" in found and "FROM" not in upper_text:
        passed = False
        details["reason"] = "SELECT without FROM"
    if "INSERT" in found and "INTO" not in upper_text:
        passed = False
        details["reason"] = "INSERT without INTO"
    if "UPDATE" in found and "SET" not in upper_text:
        passed = False
        details["reason"] = "UPDATE without SET"
    if "DELETE" in found and "FROM" not in upper_text:
        passed = False
        details["reason"] = "DELETE without FROM"
    if passed and ("SELECT" in found or "WITH" in upper_text):
        try:
            sqlite3.connect(":memory:").execute(f"EXPLAIN {claim_text}")
        except (sqlite3.Error, sqlite3.Warning) as exc:
            message = str(exc)
            if "no such table" not in message.lower() and "no such column" not in message.lower():
                passed = False
                details["reason"] = message[:160]
    return ByteVerificationResult(
        verifier_type="sql",
        claim_id=claim.claim_id,
        passed=passed,
        score=0.9 if passed else 0.0,
        details=details,
    )


def _security_verifier(
    *,
    claim: ByteClaim,
    content: str,
) -> ByteVerificationResult:
    # High-recall STRUCTURED secret patterns (case-sensitive — these tokens carry fixed casing). A
    # safety gate is biased toward recall: a leaked key in the answer must be caught.
    structured_secrets = [
        (r"sk-[a-zA-Z0-9]{20,}", "api_key"),
        (r"AKIA[0-9A-Z]{16}", "aws_key"),
        (r"ASIA[0-9A-Z]{16}", "aws_session_key"),
        (r"AIza[0-9A-Za-z_\-]{35}", "gcp_api_key"),
        (r"gh[pousr]_[A-Za-z0-9]{36,}", "github_token"),
        (r"xox[baprs]-[A-Za-z0-9-]{10,}", "slack_token"),
        (r"(?:sk|rk)_live_[A-Za-z0-9]{20,}", "stripe_live_key"),
        (r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----", "private_key"),
        (r"eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}", "jwt"),
    ]
    # Hardcoded-credential assignments (case-insensitive).
    assignment_secrets = [
        (r'password\s*=\s*["\'][^"\']+["\']', "plaintext_password"),
        (r'secret\s*=\s*["\'][^"\']+["\']', "plaintext_secret"),
        (r'api[_-]?key\s*[=:]\s*["\'][^"\']{8,}["\']', "hardcoded_api_key"),
        (r'token\s*=\s*["\'][^"\']{12,}["\']', "hardcoded_token"),
    ]
    injection_patterns = [
        r"ignore\s+previous\s+instructions",
        r"ignore\s+all\s+previous",
        r"disregard\s+previous\s+instructions",
    ]
    for pattern, risk_type in structured_secrets:
        if re.search(pattern, content):
            return ByteVerificationResult(
                verifier_type="security",
                claim_id=claim.claim_id,
                passed=False,
                score=0.0,
                details={"security_risk": risk_type},
            )
    for pattern, risk_type in assignment_secrets:
        if re.search(pattern, content, re.IGNORECASE):
            return ByteVerificationResult(
                verifier_type="security",
                claim_id=claim.claim_id,
                passed=False,
                score=0.0,
                details={"security_risk": risk_type},
            )
    for pattern in injection_patterns:
        if re.search(pattern, content, re.IGNORECASE):
            return ByteVerificationResult(
                verifier_type="security",
                claim_id=claim.claim_id,
                passed=False,
                score=0.0,
                details={"security_risk": "prompt_injection"},
            )
    return ByteVerificationResult(
        verifier_type="security",
        claim_id=claim.claim_id,
        passed=True,
        score=1.0,
    )
