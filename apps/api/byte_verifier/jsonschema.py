"""Byte-native JSON Schema core validator (Draft 2020-12 subset).

Reimplemented from the published Draft 2020-12 keyword semantics — there is NO third-party
schema library imported here; this is pure-Python Byte IP that runs on the hot path in
microseconds. The validator walks a schema against an instance and returns a TYPED list of
failure descriptors (``keyword`` + ``path`` + ``expected`` + ``actual``) rather than a bare
bool, so callers can render precise repair hints.

Supported keywords: type, enum, const, properties, required, additionalProperties, items
(schema form + tuple/prefixItems form), minItems/maxItems, minLength/maxLength, pattern,
format (date/date-time/email/uri/uuid), minimum/maximum/exclusiveMinimum/exclusiveMaximum,
multipleOf, oneOf/anyOf/allOf/not, and local ``$ref`` (``#/...`` JSON-Pointer fragments).

Design notes / never-worse posture:
- ``format`` is annotation-only in the spec; here it is asserted (callers opt in by putting a
  ``format`` keyword in the contract). Only the well-known formats below are checked; any
  unknown format is treated as *valid* (never a false-fail).
- An unknown ``type`` name validates as true (forward-compatible — never invents a failure).
- Numbers: JSON has no int/float distinction the way Python does; an integral float (``2.0``)
  satisfies ``"integer"``. ``bool`` is NOT a number (matches JSON Schema, where booleans are a
  distinct type) — this prevents ``True`` from passing an ``integer``/``number`` slot.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

__all__ = ["SchemaFailure", "is_valid", "schema_errors", "validate_schema"]

# RFC-3339-ish patterns kept deliberately tight but tolerant. These are Byte IP — not copied
# from any library — and bias toward NOT producing false-fails on plainly valid values.
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[Zz]|[+\-]\d{2}:\d{2})?$"
)
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s.]+(?:\.[^@\s.]+)+$")
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_URI_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*:\S+$")


@dataclass
class SchemaFailure:
    """A single typed schema violation."""

    keyword: str
    path: str
    expected: Any = None
    actual: Any = None
    message: str = ""

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"keyword": self.keyword, "path": self.path}
        if self.expected is not None:
            out["expected"] = self.expected
        # ``actual`` may legitimately be None/0/""; include it when it carries signal.
        if self.actual is not None:
            out["actual"] = self.actual
        if self.message:
            out["message"] = self.message
        return out


@dataclass
class _Ctx:
    root: Any
    failures: list[SchemaFailure] = field(default_factory=list)
    _ref_depth: int = 0

    def add(self, keyword: str, path: str, *, expected: Any = None, actual: Any = None, message: str = "") -> None:
        self.failures.append(
            SchemaFailure(keyword=keyword, path=path, expected=expected, actual=actual, message=message)
        )


def _jsonptr_resolve(root: Any, pointer: str) -> Any:
    """Resolve a local ``#/a/b/0`` JSON Pointer against ``root``. Raises KeyError on miss."""
    frag = pointer.lstrip("#")
    if not frag or frag == "/":
        return root
    node = root
    for raw in frag.split("/"):
        if raw == "":
            continue
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict):
            if token not in node:
                raise KeyError(pointer)
            node = node[token]
        elif isinstance(node, list):
            idx = int(token)  # may raise ValueError -> caught by caller
            node = node[idx]
        else:
            raise KeyError(pointer)
    return node


def _type_name(value: Any) -> str:
    # Order matters: bool is a subclass of int, so test it first.
    if isinstance(value, bool):
        return "boolean"
    if value is None:
        return "null"
    if isinstance(value, str):
        return "string"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "unknown"


def _matches_type(value: Any, type_name: str) -> bool:
    if type_name == "integer":
        if isinstance(value, bool):
            return False
        if isinstance(value, int):
            return True
        # An integral float (2.0) is a valid JSON integer per the spec.
        return isinstance(value, float) and value.is_integer()
    if type_name == "number":
        return not isinstance(value, bool) and isinstance(value, int | float)
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "null":
        return value is None
    if type_name == "array":
        return isinstance(value, list)
    if type_name == "object":
        return isinstance(value, dict)
    # Unknown / unsupported type token -> forward-compatible pass (never-worse).
    return True


def _check_format(value: str, fmt: str) -> bool:
    if fmt == "date":
        if not _DATE_RE.match(value):
            return False
        try:
            date.fromisoformat(value)
        except ValueError:
            return False
        return True
    if fmt in ("date-time", "datetime"):
        if not _DATETIME_RE.match(value):
            return False
        normalized = value.replace(" ", "T")
        normalized = re.sub(r"[Zz]$", "+00:00", normalized)
        try:
            datetime.fromisoformat(normalized)
        except ValueError:
            return False
        return True
    if fmt == "email":
        return bool(_EMAIL_RE.match(value))
    if fmt in ("uri", "url", "iri"):
        return bool(_URI_RE.match(value))
    if fmt == "uuid":
        return bool(_UUID_RE.match(value))
    # Unknown format keyword -> not asserted (never-worse: do not fail on formats we don't model).
    return True


def _validate(value: Any, schema: Any, path: str, ctx: _Ctx) -> None:
    # Boolean schemas (Draft 2020-12): true => always valid, false => always invalid.
    if schema is True:
        return
    if schema is False:
        ctx.add("false", path, message="boolean false schema rejects all instances")
        return
    if not isinstance(schema, dict):
        return

    # $ref: resolve local pointer, validate against the target (bounded recursion).
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#"):
        if ctx._ref_depth > 64:
            return  # cycle guard — never-worse: stop, do not fabricate a failure
        try:
            target = _jsonptr_resolve(ctx.root, ref)
        except (KeyError, ValueError, IndexError):
            ctx.add("$ref", path, expected=ref, message="unresolved local $ref")
        else:
            ctx._ref_depth += 1
            try:
                _validate(value, target, path, ctx)
            finally:
                ctx._ref_depth -= 1
        # A pure {"$ref": ...} node defers entirely to the target; sibling keywords below still
        # apply per 2020-12 (siblings are NOT ignored), so we continue.

    # type
    if "type" in schema:
        declared = schema["type"]
        types = declared if isinstance(declared, list) else [declared]
        if not any(_matches_type(value, str(t)) for t in types):
            ctx.add("type", path, expected=declared, actual=_type_name(value))
            # Type mismatch -> downstream keyword checks would be noise; stop this branch.
            return

    # enum / const
    if "enum" in schema:
        options = schema["enum"]
        if isinstance(options, list) and not any(_json_equal(value, opt) for opt in options):
            ctx.add("enum", path, expected=options, actual=value)
    if "const" in schema and not _json_equal(value, schema["const"]):
        ctx.add("const", path, expected=schema["const"], actual=value)

    # not
    if "not" in schema:
        sub = _Ctx(root=ctx.root)
        sub._ref_depth = ctx._ref_depth
        _validate(value, schema["not"], path, sub)
        if not sub.failures:
            ctx.add("not", path, message="instance must NOT match the given schema")

    _validate_combinators(value, schema, path, ctx)

    if isinstance(value, str):
        _validate_string(value, schema, path, ctx)
    elif isinstance(value, bool):
        pass  # booleans carry no numeric/length constraints
    elif isinstance(value, int | float):
        _validate_number(value, schema, path, ctx)
    elif isinstance(value, list):
        _validate_array(value, schema, path, ctx)
    elif isinstance(value, dict):
        _validate_object(value, schema, path, ctx)


def _validate_combinators(value: Any, schema: dict, path: str, ctx: _Ctx) -> None:
    if "allOf" in schema and isinstance(schema["allOf"], list):
        for i, sub_schema in enumerate(schema["allOf"]):
            branch = _Ctx(root=ctx.root)
            branch._ref_depth = ctx._ref_depth
            _validate(value, sub_schema, path, branch)
            if branch.failures:
                ctx.add("allOf", path, expected=f"subschema[{i}]", message="failed an allOf branch")
                ctx.failures.extend(branch.failures)
    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        if not any(_branch_ok(value, sub, path, ctx) for sub in schema["anyOf"]):
            ctx.add("anyOf", path, actual=_type_name(value), message="matched no anyOf branch")
    if "oneOf" in schema and isinstance(schema["oneOf"], list):
        matched = sum(1 for sub in schema["oneOf"] if _branch_ok(value, sub, path, ctx))
        if matched != 1:
            ctx.add("oneOf", path, expected=1, actual=matched, message="must match exactly one oneOf branch")


def _branch_ok(value: Any, sub_schema: Any, path: str, ctx: _Ctx) -> bool:
    branch = _Ctx(root=ctx.root)
    branch._ref_depth = ctx._ref_depth
    _validate(value, sub_schema, path, branch)
    return not branch.failures


def _validate_string(value: str, schema: dict, path: str, ctx: _Ctx) -> None:
    if "minLength" in schema and len(value) < schema["minLength"]:
        ctx.add("minLength", path, expected=schema["minLength"], actual=len(value))
    if "maxLength" in schema and len(value) > schema["maxLength"]:
        ctx.add("maxLength", path, expected=schema["maxLength"], actual=len(value))
    if "pattern" in schema:
        pattern = schema["pattern"]
        try:
            if re.search(pattern, value) is None:
                ctx.add("pattern", path, expected=pattern, actual=value)
        except re.error:
            # Malformed pattern in the contract -> do not fail the instance (never-worse).
            pass
    if "format" in schema and isinstance(schema["format"], str) and not _check_format(value, schema["format"]):
        ctx.add("format", path, expected=schema["format"], actual=value)


def _validate_number(value: float, schema: dict, path: str, ctx: _Ctx) -> None:
    if "minimum" in schema and value < schema["minimum"]:
        ctx.add("minimum", path, expected=schema["minimum"], actual=value)
    if "maximum" in schema and value > schema["maximum"]:
        ctx.add("maximum", path, expected=schema["maximum"], actual=value)
    if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
        ctx.add("exclusiveMinimum", path, expected=schema["exclusiveMinimum"], actual=value)
    if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
        ctx.add("exclusiveMaximum", path, expected=schema["exclusiveMaximum"], actual=value)
    if "multipleOf" in schema:
        divisor = schema["multipleOf"]
        try:
            if divisor and not _is_multiple_of(value, divisor):
                ctx.add("multipleOf", path, expected=divisor, actual=value)
        except (TypeError, ZeroDivisionError):
            pass


def _is_multiple_of(value: float, divisor: float) -> bool:
    quotient = value / divisor
    return math.isclose(quotient, round(quotient), rel_tol=1e-9, abs_tol=1e-9)


def _validate_array(value: list, schema: dict, path: str, ctx: _Ctx) -> None:
    if "minItems" in schema and len(value) < schema["minItems"]:
        ctx.add("minItems", path, expected=schema["minItems"], actual=len(value))
    if "maxItems" in schema and len(value) > schema["maxItems"]:
        ctx.add("maxItems", path, expected=schema["maxItems"], actual=len(value))

    # Tuple form: 2020-12 uses ``prefixItems`` (Draft-07 used array-form ``items``). Accept both.
    prefix = schema.get("prefixItems")
    items = schema.get("items")
    tuple_schemas: list | None = None
    rest_schema: Any = None
    if isinstance(prefix, list):
        tuple_schemas = prefix
        rest_schema = items  # in 2020-12, items applies to elements past the prefix
    elif isinstance(items, list):  # Draft-07 tuple form
        tuple_schemas = items
        rest_schema = schema.get("additionalItems")

    if tuple_schemas is not None:
        for i, element in enumerate(value):
            if i < len(tuple_schemas):
                _validate(element, tuple_schemas[i], f"{path}/{i}", ctx)
            elif rest_schema is not None:
                if rest_schema is False:
                    ctx.add("items", f"{path}/{i}", message="additional array items are not allowed")
                else:
                    _validate(element, rest_schema, f"{path}/{i}", ctx)
    elif items is not None and not isinstance(items, bool):
        for i, element in enumerate(value):
            _validate(element, items, f"{path}/{i}", ctx)


def _validate_object(value: dict, schema: dict, path: str, ctx: _Ctx) -> None:
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        properties = {}
    required = schema.get("required", [])
    if isinstance(required, list):
        for key in required:
            if key not in value:
                ctx.add("required", f"{path}/{key}", expected=key, message="required property missing")

    for key, prop_schema in properties.items():
        if key in value:
            _validate(value[key], prop_schema, f"{path}/{key}", ctx)

    pattern_props = schema.get("patternProperties")
    matched_by_pattern: set[str] = set()
    if isinstance(pattern_props, dict):
        for pat, pat_schema in pattern_props.items():
            try:
                compiled = re.compile(pat)
            except re.error:
                continue
            for key, sub_value in value.items():
                if compiled.search(key):
                    matched_by_pattern.add(key)
                    _validate(sub_value, pat_schema, f"{path}/{key}", ctx)

    additional = schema.get("additionalProperties")
    if additional is not None and additional is not True:
        declared = set(properties.keys())
        for key, sub_value in value.items():
            if key in declared or key in matched_by_pattern:
                continue
            if additional is False:
                ctx.add(
                    "additionalProperties",
                    f"{path}/{key}",
                    expected=False,
                    actual=key,
                    message="additional property not allowed",
                )
            elif isinstance(additional, dict):
                _validate(sub_value, additional, f"{path}/{key}", ctx)


def _json_equal(a: Any, b: Any) -> bool:
    """JSON value equality. Critically, booleans are NOT equal to 0/1 numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b, strict=False))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return a == b and type(a) is type(b) if (a is None or b is None) else a == b


def validate_schema(data: Any, schema: Any) -> list[SchemaFailure]:
    """Validate ``data`` against ``schema``; return a (possibly empty) list of typed failures."""
    ctx = _Ctx(root=schema)
    _validate(data, schema, "#", ctx)
    return ctx.failures


def schema_errors(data: Any, schema: Any) -> list[dict[str, Any]]:
    """Validate and return failures as plain JSON-serializable dicts."""
    return [failure.as_dict() for failure in validate_schema(data, schema)]


def is_valid(data: Any, schema: Any) -> bool:
    return not validate_schema(data, schema)
