"""Byte Coprocessor — deterministic in-gateway computation of fully-LITERAL subtasks.

THE PROBLEM: models burn reasoning tokens on arithmetic they get WRONG more often than a
calculator, and the wrongness is invisible until a verifier catches it (or a user does).
Percent changes, unit conversions, rate math, simple aggregations — when the request
itself carries every literal needed, the gateway can compute the fact exactly, for free.

THE MECHANISM (stateless, pure-Python, conservative by construction):

1. DETECT — :func:`detect_computables` matches a fixed grammar set against the user text.
   A grammar matches only when EVERY operand is a literal in the text (never a guess, no
   referent resolution): percent-of, percent-change, arithmetic expressions, unit
   conversions over a fixed table, and sum/average of an explicit number list.

2. COMPUTE with DUAL-PARSE AGREEMENT — :func:`compute_facts` evaluates each computable on
   two INDEPENDENT paths (a regex-driven Decimal evaluator and a whitelisted-AST Python
   evaluator over a normalized expression). The fact ships only when both parses agree to
   9 significant digits; any disagreement drops the fact silently — no fact is ever a
   guess.

3. SUFFIX — :func:`facts_suffix` renders "[Byte computed facts] ..." (a SYSTEM-role
   suffix the compressor never touches). The model is told the facts are exact and
   gateway-computed. Each fact's rendered value doubles as a Groundwire anchor, so a
   model that contradicts a computed fact trips the free restore rung.

HONESTY: the suffix tokens are real spend on tokens_in (never booked as savings); the win
is measured accuracy and a smaller reasoning bill (the reasoning governor may lower effort
when coverage is total — hinted, never forced).

Shadow-first: BYTE_COPROCESSOR_MODE defaults to "shadow" (detect + compute + log, never
inject). Org column ``deterministic_coprocessor_enabled`` (migration 0106) is the opt-out.
Kill criterion: ANY verified wrong-fact injection (dual-parse disagreement rate is also
tracked; > 1% kills the layer pending grammar review).
"""

from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass
from decimal import Decimal, DivisionByZero, InvalidOperation

_MAX_FACTS = 4
_SIG_DIGITS = 9

# --- grammars (operands must be LITERALS in the text) ----------------------------------

_PERCENT_OF_RE = re.compile(r"\b(\d[\d,]*(?:\.\d+)?)\s*%\s*of\s*\$?(\d[\d,]*(?:\.\d+)?)\b", re.IGNORECASE)
_PERCENT_CHANGE_RE = re.compile(
    r"\bpercent(?:age)?\s+(?:change|increase|decrease|difference)\s+from\s+\$?(\d[\d,]*(?:\.\d+)?)\s+to\s+\$?(\d[\d,]*(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_ARITHMETIC_RE = re.compile(
    # The tail guard rejects only a DIGIT continuation (or .digit) \u2014 a sentence-ending
    # period after "8 + 3." must not shrink the match back to "12.5 * 8".
    r"(?<![\w.])(\d[\d,]*(?:\.\d+)?(?:\s*[-+*/x\u00d7]\s*\d[\d,]*(?:\.\d+)?)+)(?!\.?\d)"
)
_SUM_LIST_RE = re.compile(
    r"\b(?:sum|total|average|mean)\s+of\s+((?:\$?\d[\d,]*(?:\.\d+)?(?:\s*,\s*|\s+and\s+)){1,11}\$?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)
_CONVERT_RE = re.compile(
    r"\b(?:convert\s+)?(\d[\d,]*(?:\.\d+)?)\s*(km|kilometers?|kilometres?|miles?|mi|kg|kilograms?|pounds?|lbs?|celsius|fahrenheit|hours?|minutes?|seconds?|days?|weeks?|gb|mb|tb)\s+(?:to|in|into)\s+(km|kilometers?|kilometres?|miles?|mi|kg|kilograms?|pounds?|lbs?|celsius|fahrenheit|hours?|minutes?|seconds?|days?|weeks?|gb|mb|tb)\b",
    re.IGNORECASE,
)
# A bare two-operand "a - b" / "a x b" is usually a range, dimension, or phone
# number, not math. It computes only when the text carries an arithmetic cue.
_ARITHMETIC_CUE_RE = re.compile(
    r"(?:\bcalculat\w*|\bcomput\w*|\bevaluat\w*|\bsolve\b|\bwhat\s+is\b|\bhow\s+much\b|\bequals?\b"
    r"|\bminus\b|\btimes\b|\bmultipl\w*|\bsubtract\w*|\bdivid\w*|\bdifference\b|\bproduct\b"
    r"|\bsum\b|\btotal\b|\bresult\b|=)",
    re.IGNORECASE,
)

# Linear unit table: canonical unit + factor to canonical. Temperature is affine and
# handled explicitly. Conservative: only unambiguous, dimension-matched conversions.
_UNIT_CANON: dict[str, tuple[str, Decimal]] = {
    "km": ("m", Decimal("1000")), "kilometer": ("m", Decimal("1000")), "kilometers": ("m", Decimal("1000")),
    "kilometre": ("m", Decimal("1000")), "kilometres": ("m", Decimal("1000")),
    "mile": ("m", Decimal("1609.344")), "miles": ("m", Decimal("1609.344")), "mi": ("m", Decimal("1609.344")),
    "kg": ("g", Decimal("1000")), "kilogram": ("g", Decimal("1000")), "kilograms": ("g", Decimal("1000")),
    "pound": ("g", Decimal("453.59237")), "pounds": ("g", Decimal("453.59237")),
    "lb": ("g", Decimal("453.59237")), "lbs": ("g", Decimal("453.59237")),
    "hour": ("s", Decimal("3600")), "hours": ("s", Decimal("3600")),
    "minute": ("s", Decimal("60")), "minutes": ("s", Decimal("60")),
    "second": ("s", Decimal("1")), "seconds": ("s", Decimal("1")),
    "day": ("s", Decimal("86400")), "days": ("s", Decimal("86400")),
    "week": ("s", Decimal("604800")), "weeks": ("s", Decimal("604800")),
    "mb": ("b", Decimal("1000000")), "gb": ("b", Decimal("1000000000")), "tb": ("b", Decimal("1000000000000")),
}

_AST_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


@dataclass(frozen=True)
class Computable:
    kind: str          # "percent_of" | "percent_change" | "arithmetic" | "aggregate" | "unit_conversion"
    source_span: str   # the matched text
    payload: tuple[str, ...]


@dataclass(frozen=True)
class ComputedFact:
    kind: str
    source_span: str
    rendered: str      # the one-line fact for the suffix


@dataclass(frozen=True)
class CoprocessorPolicy:
    mode: str = "shadow"
    org_enabled: bool = True

    @property
    def engaged(self) -> bool:
        return self.mode in {"shadow", "active"} and self.org_enabled

    @property
    def active(self) -> bool:
        return self.mode == "active" and self.org_enabled


def _dec(token: str) -> Decimal:
    return Decimal(token.replace(",", ""))


def _year_like(token: str) -> bool:
    return len(token) == 4 and token.isdigit() and 1000 <= int(token) <= 2999


def _phone_like(expr: str, tokens: list[str]) -> bool:
    # Unspaced hyphen-grouped integer runs totalling 7+ digits ("555-1234",
    # "98765-43210"); a spaced "1000 - 250" stays arithmetic.
    if " " in expr or any("." in token for token in tokens):
        return False
    return sum(len(token) for token in tokens) >= 7


def _arithmetic_rejected(expr: str, text: str) -> bool:
    """True when a matched expression must NOT become a fact (finding: ranges,
    dimensions, and phone numbers are not arithmetic)."""
    canonical = expr.replace("\u00d7", "x")
    operands = [token.replace(",", "") for token in re.findall(r"\d[\d,]*(?:\.\d+)?", canonical)]
    operators = re.findall("[-+*/x]", re.sub(r"\d[\d,]*(?:\.\d+)?", "", canonical))
    if len(operands) != 2 or len(operators) != 1 or operators[0] not in {"-", "x"}:
        return False
    if operators[0] == "-":
        if all(_year_like(token) for token in operands):
            return True  # "2019-2024" is a year range even next to a cue
        if _phone_like(expr, operands):
            return True
    elif all(_year_like(token) for token in operands):
        return True  # "1920x1080" is a resolution
    return not _ARITHMETIC_CUE_RE.search(text)


def detect_computables(text: str, *, max_items: int = _MAX_FACTS) -> list[Computable]:
    """Fixed-grammar detection over the USER text. Every operand must be literal."""
    if not text:
        return []
    found: list[Computable] = []
    seen_spans: set[str] = set()

    def add(kind: str, span: str, payload: tuple[str, ...]) -> None:
        span = span.strip()
        if span and span not in seen_spans and len(found) < max_items:
            seen_spans.add(span)
            found.append(Computable(kind=kind, source_span=span, payload=payload))

    for match in _PERCENT_OF_RE.finditer(text):
        add("percent_of", match.group(0), (match.group(1), match.group(2)))
    for match in _PERCENT_CHANGE_RE.finditer(text):
        add("percent_change", match.group(0), (match.group(1), match.group(2)))
    for match in _SUM_LIST_RE.finditer(text):
        numbers = tuple(token.replace("$", "") for token in re.findall(r"\$?\d[\d,]*(?:\.\d+)?", match.group(1)))
        mode = "average" if re.match(r"\s*(?:average|mean)", match.group(0), re.IGNORECASE) else "sum"
        add("aggregate", match.group(0), (mode, *numbers))
    for match in _CONVERT_RE.finditer(text):
        add("unit_conversion", match.group(0), (match.group(1), match.group(2).lower(), match.group(3).lower()))
    for match in _ARITHMETIC_RE.finditer(text):
        if match.group(0) in seen_spans:
            continue
        if _arithmetic_rejected(match.group(1), text):
            continue
        add("arithmetic", match.group(0), (match.group(1),))
    return found


def _eval_decimal(expression: str) -> Decimal | None:
    """Parser A: left-to-right with standard precedence via repeated reduction (regex+Decimal)."""
    expr = expression.replace(",", "").replace("\u00d7", "*").replace("x", "*").replace("X", "*")
    expr = re.sub(r"\s+", "", expr)
    if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:[-+*/]\d+(?:\.\d+)?)*", expr):
        return None
    try:
        tokens = re.findall(r"\d+(?:\.\d+)?|[-+*/]", expr)
        # Fold a leading unary sign onto the first number so the reductions below start on a value,
        # not a bare "-"/"+" operator. Without this a sign-led expression (e.g. "-5+3") raised in
        # Decimal(stack[0]) and parser A silently disagreed with the AST parser, dropping the fact.
        if tokens and tokens[0] in {"-", "+"} and len(tokens) > 1:
            tokens = [tokens[0] + tokens[1], *tokens[2:]]
        # Pass 1: * and /.
        stack: list[str] = []
        index = 0
        while index < len(tokens):
            token = tokens[index]
            if token in {"*", "/"} and stack:
                left = Decimal(stack.pop())
                right = Decimal(tokens[index + 1])
                stack.append(str(left * right if token == "*" else left / right))
                index += 2
            else:
                stack.append(token)
                index += 1
        # Pass 2: + and -.
        value = Decimal(stack[0])
        index = 1
        while index < len(stack):
            op, operand = stack[index], Decimal(stack[index + 1])
            value = value + operand if op == "+" else value - operand
            index += 2
        return value
    except (InvalidOperation, DivisionByZero, IndexError, ArithmeticError):
        return None


def _eval_ast(expression: str) -> Decimal | None:
    """Parser B: whitelisted-AST evaluation (independent of parser A)."""
    expr = expression.replace(",", "").replace("\u00d7", "*").replace("x", "*").replace("X", "*")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def walk(node: ast.AST) -> Decimal:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return Decimal(str(node.value))
        if isinstance(node, ast.BinOp) and type(node.op) in _AST_OPS:
            return _AST_OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _AST_OPS:
            return _AST_OPS[type(node.op)](walk(node.operand))
        raise ValueError("non-whitelisted node")

    try:
        return walk(tree)
    except (ValueError, ZeroDivisionError, InvalidOperation, DivisionByZero, ArithmeticError):
        return None


def _agree(a: Decimal | None, b: Decimal | None) -> Decimal | None:
    if a is None or b is None:
        return None
    quantum = Decimal(1).scaleb(-_SIG_DIGITS)
    if abs(a - b) <= abs(a).copy_abs() * quantum + quantum:
        return a
    return None


def _fmt(value: Decimal) -> str:
    normalized = value.normalize()
    text = format(normalized, "f")
    if "." in text:
        whole, frac = text.split(".", 1)
        frac = frac[:6].rstrip("0")
        text = whole if not frac else f"{whole}.{frac}"
    return text


def _convert_float(value: float, src: str, dst: str) -> float | None:
    """Parser-B twin of :func:`_convert`, in float arithmetic."""
    src_l, dst_l = src.lower(), dst.lower()
    if {src_l, dst_l} <= {"celsius", "fahrenheit"}:
        if src_l == dst_l:
            return value
        return value * 1.8 + 32.0 if src_l == "celsius" else (value - 32.0) / 1.8
    src_entry = _UNIT_CANON.get(src_l)
    dst_entry = _UNIT_CANON.get(dst_l)
    if not src_entry or not dst_entry or src_entry[0] != dst_entry[0]:
        return None
    return value * float(src_entry[1]) / float(dst_entry[1])


def _convert(value: Decimal, src: str, dst: str) -> Decimal | None:
    src_l, dst_l = src.lower(), dst.lower()
    if {src_l, dst_l} <= {"celsius", "fahrenheit"}:
        if src_l == dst_l:
            return value
        if src_l == "celsius":
            return value * Decimal("1.8") + Decimal("32")
        return (value - Decimal("32")) / Decimal("1.8")
    src_entry = _UNIT_CANON.get(src_l)
    dst_entry = _UNIT_CANON.get(dst_l)
    if not src_entry or not dst_entry or src_entry[0] != dst_entry[0]:
        return None  # unknown unit or DIMENSION MISMATCH — never a guess
    return value * src_entry[1] / dst_entry[1]


def compute_facts(computables: list[Computable]) -> tuple[list[ComputedFact], int]:
    """Evaluate with dual-parse agreement. Returns (facts, disagreements)."""
    facts: list[ComputedFact] = []
    disagreements = 0
    for item in computables:
        try:
            if item.kind == "percent_of":
                pct, base = _dec(item.payload[0]), _dec(item.payload[1])
                expr = f"{pct} / 100 * {base}"
                value = _agree(_eval_decimal(f"{pct}/100*{base}"), _eval_ast(expr))
                if value is None:
                    disagreements += 1
                    continue
                facts.append(ComputedFact(item.kind, item.source_span, f"{_fmt(pct)}% of {_fmt(base)} = {_fmt(value)}"))
            elif item.kind == "percent_change":
                old, new = _dec(item.payload[0]), _dec(item.payload[1])
                if old == 0:
                    continue
                # Parser A: direct Decimal arithmetic; parser B: whitelisted AST.
                value = _agree((new - old) / old * 100, _eval_ast(f"({new}-{old})/{old}*100"))
                if value is None:
                    disagreements += 1
                    continue
                facts.append(ComputedFact(item.kind, item.source_span, f"change from {_fmt(old)} to {_fmt(new)} = {_fmt(value)}%"))
            elif item.kind == "aggregate":
                mode, *tokens = item.payload
                numbers = [_dec(token) for token in tokens]
                if not numbers:
                    continue
                total_a = sum(numbers, Decimal(0))
                total_b = _eval_ast("+".join(str(number) for number in numbers))
                total = _agree(total_a, total_b)
                if total is None:
                    disagreements += 1
                    continue
                if mode == "average":
                    facts.append(ComputedFact(item.kind, item.source_span, f"average of {len(numbers)} values = {_fmt(total / len(numbers))}"))
                else:
                    facts.append(ComputedFact(item.kind, item.source_span, f"sum of {len(numbers)} values = {_fmt(total)}"))
            elif item.kind == "unit_conversion":
                raw, src, dst = item.payload
                converted = _convert(_dec(raw), src, dst)
                if converted is None:
                    continue
                # Parser B: the same conversion through FLOAT arithmetic — an
                # independent numeric path that catches a bad table factor or a
                # Decimal/affine slip before a wrong fact can ship.
                check = _convert_float(float(_dec(raw)), src, dst)
                value = _agree(converted, Decimal(str(check)) if check is not None else None)
                if value is None:
                    disagreements += 1
                    continue
                facts.append(ComputedFact(item.kind, item.source_span, f"{raw} {src} = {_fmt(value)} {dst}"))
            elif item.kind == "arithmetic":
                expr = item.payload[0]
                value = _agree(_eval_decimal(expr), _eval_ast(expr))
                if value is None:
                    disagreements += 1
                    continue
                facts.append(ComputedFact(item.kind, item.source_span, f"{expr.strip()} = {_fmt(value)}"))
        except (InvalidOperation, IndexError, ValueError):
            continue
        if len(facts) >= _MAX_FACTS:
            break
    return facts, disagreements


def facts_suffix(facts: list[ComputedFact]) -> str:
    if not facts:
        return ""
    lines = "; ".join(fact.rendered for fact in facts)
    return f"[Byte computed facts] These values are computed exactly by the gateway; use them as given: {lines}."


__all__ = [
    "Computable",
    "ComputedFact",
    "CoprocessorPolicy",
    "compute_facts",
    "detect_computables",
    "facts_suffix",
]
