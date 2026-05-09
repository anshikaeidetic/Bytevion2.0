from __future__ import annotations

import ast
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
VERSIONS_DIR = ROOT / "apps" / "api" / "alembic" / "versions"
PREFIX_RE = re.compile(r"^(\d{4})_.+\.py$")
REVISION_RE = re.compile(r"^\d{4}$")
BAD_BOOLEAN_DEFAULTS = {"0", "1"}


@dataclass(frozen=True)
class RevisionFile:
    path: Path
    revision: str
    down_revision: str | None
    prefix: int

    @property
    def relpath(self) -> str:
        return self.path.relative_to(ROOT).as_posix()


def _assignment(tree: ast.Module, name: str) -> Any:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return ast.literal_eval(node.value)
    raise ValueError(f"missing {name}")


def _normalize_down_revision(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (tuple, list)):
        raise ValueError(f"merge revisions are not allowed: {value!r}")
    raise ValueError(f"unsupported down_revision value: {value!r}")


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _is_boolean_type(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and _dotted_name(node.func).endswith("Boolean")


def _is_bad_boolean_default(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value in BAD_BOOLEAN_DEFAULTS
    if isinstance(node, ast.Call) and _dotted_name(node.func).endswith("text"):
        if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            return node.args[0].value in BAD_BOOLEAN_DEFAULTS
    return False


def _postgres_boolean_default_failures(path: Path) -> list[str]:
    failures: list[str] = []
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not _dotted_name(node.func).endswith("Column"):
            continue
        if not any(_is_boolean_type(arg) for arg in node.args):
            continue
        for keyword in node.keywords:
            if keyword.arg == "server_default" and _is_bad_boolean_default(keyword.value):
                relpath = path.relative_to(ROOT).as_posix()
                failures.append(
                    f"{relpath}:{node.lineno}: Boolean server_default must use sa.true() or sa.false()"
                )
    return failures


def _load_revision(path: Path) -> RevisionFile:
    match = PREFIX_RE.match(path.name)
    if not match:
        raise ValueError("migration filename must start with a four digit revision prefix")
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    revision = _assignment(tree, "revision")
    if not isinstance(revision, str):
        raise ValueError("revision must be a string")
    if not REVISION_RE.match(revision):
        raise ValueError("revision must be the four digit migration prefix")
    down_revision = _normalize_down_revision(_assignment(tree, "down_revision"))
    return RevisionFile(path=path, revision=revision, down_revision=down_revision, prefix=int(match.group(1)))


def _ordered_chain(base: RevisionFile, children: dict[str, list[RevisionFile]]) -> list[RevisionFile]:
    chain = [base]
    current = base
    while children.get(current.revision):
        child_list = children[current.revision]
        if len(child_list) != 1:
            break
        current = child_list[0]
        chain.append(current)
    return chain


def _load_revisions() -> tuple[list[RevisionFile], list[str]]:
    failures: list[str] = []
    records: list[RevisionFile] = []
    for path in sorted(VERSIONS_DIR.glob("*.py")):
        try:
            records.append(_load_revision(path))
            failures.extend(_postgres_boolean_default_failures(path))
        except Exception as exc:
            failures.append(f"{path.relative_to(ROOT).as_posix()}: {exc}")
    return records, failures


def _identity_failures(records: list[RevisionFile]) -> list[str]:
    failures: list[str] = []
    revision_counts = Counter(record.revision for record in records)
    for revision, count in sorted(revision_counts.items()):
        if count > 1:
            failures.append(f"duplicate revision id: {revision}")
    prefix_counts = Counter(record.prefix for record in records)
    for prefix, count in sorted(prefix_counts.items()):
        if count > 1:
            failures.append(f"duplicate migration prefix: {prefix:04d}")
    for record in records:
        if record.prefix != int(record.revision):
            failures.append(f"{record.relpath}: filename prefix must match revision id {record.revision}")
    prefixes = sorted(prefix_counts)
    if prefixes:
        expected = list(range(1, len(prefixes) + 1))
        if prefixes != expected:
            failures.append(f"migration prefixes must be contiguous 0001..{len(prefixes):04d}")
    return failures


def _build_graph(records: list[RevisionFile]) -> tuple[dict[str, list[RevisionFile]], list[RevisionFile], list[str]]:
    failures: list[str] = []
    by_revision = {record.revision: record for record in records}
    children: dict[str, list[RevisionFile]] = defaultdict(list)
    bases: list[RevisionFile] = []
    for record in records:
        if record.down_revision is None:
            bases.append(record)
            continue
        parent = by_revision.get(record.down_revision)
        if parent is None:
            failures.append(f"{record.relpath}: missing parent revision {record.down_revision}")
            continue
        children[parent.revision].append(record)
    return children, bases, failures


def _graph_failures(records: list[RevisionFile]) -> tuple[list[str], str]:
    failures: list[str] = []
    children, bases, graph_build_failures = _build_graph(records)
    failures.extend(graph_build_failures)
    if len(bases) != 1:
        failures.append(f"expected exactly one base revision, found {len(bases)}")
    branch_points = {
        revision: sorted(child.revision for child in child_list)
        for revision, child_list in children.items()
        if len(child_list) > 1
    }
    for revision, child_revisions in sorted(branch_points.items()):
        failures.append(f"branch point {revision}: {', '.join(child_revisions)}")
    heads = sorted((record for record in records if not children.get(record.revision)), key=lambda item: item.revision)
    if len(heads) != 1:
        failures.append(f"expected exactly one head revision, found {len(heads)}")
    if len(bases) == 1 and not branch_points:
        chain = _ordered_chain(bases[0], children)
        if len(chain) != len(records):
            failures.append(f"linear chain covers {len(chain)} of {len(records)} migrations")
        for expected_prefix, record in enumerate(chain, start=1):
            if record.prefix != expected_prefix:
                failures.append(f"{record.relpath}: expected prefix {expected_prefix:04d}")
    head = heads[0].revision if len(heads) == 1 else ""
    return failures, head


def main() -> int:
    records, failures = _load_revisions()
    failures.extend(_identity_failures(records))
    graph_failures, head = _graph_failures(records)
    failures.extend(graph_failures)

    if failures:
        print("BYTE_ALEMBIC_GRAPH_FAILED")
        for failure in failures:
            print(failure)
        return 1

    print(f"BYTE_ALEMBIC_GRAPH_PASSED head={head} migrations={len(records)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
