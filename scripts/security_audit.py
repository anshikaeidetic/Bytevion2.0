from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {
    ".cfg",
    ".css",
    ".env",
    ".example",
    ".go",
    ".html",
    ".js",
    ".json",
    ".md",
    ".mjs",
    ".ps1",
    ".py",
    ".sql",
    ".ts",
    ".tsx",
    ".txt",
    ".xml",
    ".yml",
    ".yaml",
}
SKIP_FILENAMES = {"package-lock.json", "go.sum"}
SECRET_PATTERNS = {
    "aws_access_key": re.compile(r"\b(A3T[A-Z0-9]|AKIA|ASIA)[A-Z0-9]{16}\b"),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "slack_token": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{30,}\b"),
}
ALLOWLIST_VALUES = (
    "replace-with",
    "change-me",
    "example",
    "placeholder",
    "test",
    "dummy",
    "uuid4().hex",
)


def _tracked_files() -> list[Path]:
    output = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT, text=True)
    return [path for line in output.splitlines() if line.strip() for path in [ROOT / line.strip()] if path.exists()]


def _read_text(path: Path) -> str | None:
    if path.name in SKIP_FILENAMES:
        return None
    if path.suffix.lower() not in TEXT_SUFFIXES and path.name != ".env.example":
        return None
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def _line_hits(path: Path, text: str) -> list[str]:
    rel = path.relative_to(ROOT).as_posix()
    failures: list[str] = []
    for name, pattern in SECRET_PATTERNS.items():
        for match in pattern.finditer(text):
            # A documented example/placeholder key (e.g. the canonical AWS "...EXAMPLE" key used in
            # redaction tests) is not a committed secret. A real key never contains these markers.
            if any(item in match.group(0).lower() for item in ALLOWLIST_VALUES):
                continue
            line = text.count("\n", 0, match.start()) + 1
            failures.append(f"{rel}:{line}: {name}")

    is_test_file = "/tests/" in rel or rel.startswith("tests/")
    assignment = re.compile(
        r"(?i)\b(secret|token|password|api[_-]?key|client[_-]?secret)\b\s*[:=]\s*['\"]?([^'\"\s#,]{20,})"
    )
    for match in assignment.finditer(text):
        value = match.group(2)
        lowered = value.lower()
        if any(item in lowered for item in ALLOWLIST_VALUES):
            continue
        if value.startswith("$") or value.startswith("!"):
            continue
        # A function call / expression (e.g. ``token = getToken(opts.profile)``) is code, not a
        # committed literal secret.
        if "(" in value:
            continue
        # Pure-hex fixtures inside test directories are high-entropy redaction test inputs, not real
        # secrets (production secret material is never a bare hex literal in a test file).
        if is_test_file and re.fullmatch(r"[0-9a-f]+", lowered):
            continue
        line = text.count("\n", 0, match.start()) + 1
        failures.append(f"{rel}:{line}: possible committed secret")
    return failures


def _tracked_env_failures(files: list[Path]) -> list[str]:
    failures: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if path.name.startswith(".env") and rel != ".env.example":
            failures.append(f"{rel}: environment files must not be tracked")
    return failures


def _cloudformation_failures() -> list[str]:
    path = ROOT / "deploy" / "aws" / "cloudformation.yml"
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    required = {
        "StorageEncrypted: true": "RDS storage encryption is required",
        "PubliclyAccessible: false": "RDS must not be public",
        "BackupRetentionPeriod: 7": "RDS backup retention is required",
        "scanOnPush=true": "ECR scan-on-push must stay enabled in deployment tooling",
    }
    failures = [message for marker, message in required.items() if marker not in text and marker != "scanOnPush=true"]
    deploy_script = (ROOT / "scripts" / "deploy_aws.ps1").read_text(encoding="utf-8")
    if "scanOnPush=true" not in deploy_script:
        failures.append(required["scanOnPush=true"])
    if 'BYTE_COOKIE_SECURE\n              Value: "0"' in text:
        failures.append("production cookie security must not be hard-coded off")
    return failures


def main() -> int:
    files = _tracked_files()
    failures = _tracked_env_failures(files)
    for path in files:
        text = _read_text(path)
        if text is None:
            continue
        failures.extend(_line_hits(path, text))
    failures.extend(_cloudformation_failures())

    if failures:
        print("BYTE_SECURITY_AUDIT_FAILED")
        for failure in failures:
            print(failure)
        return 1
    print("BYTE_SECURITY_AUDIT_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
