from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any
from unittest import mock

from byte_api.code_context_optimizer import (
    CodeContextResult,
    _approx_tokens,
    _budget_context,
    _dedupe_lines,
    _external_optimize,
    _trim_terminal_blocks,
    optimize_code_context_messages,
)

MODULE = "byte_api.code_context_optimizer"


# ---------------------------------------------------------------------------
# _approx_tokens
# ---------------------------------------------------------------------------
def test_approx_tokens_empty() -> None:
    assert _approx_tokens("") == 0


def test_approx_tokens_short_is_at_least_one() -> None:
    assert _approx_tokens("a") == 1


def test_approx_tokens_scales_with_length() -> None:
    # 8 chars -> (8 + 3) // 4 == 2
    assert _approx_tokens("abcdefgh") == 2


# ---------------------------------------------------------------------------
# CodeContextResult.metrics
# ---------------------------------------------------------------------------
def test_metrics_returns_full_mapping() -> None:
    result = CodeContextResult(
        messages=[{"content": "x"}],
        status="optimized",
        reason="reduced code context",
        original_tokens=10,
        optimized_tokens=4,
        tokens_saved=6,
        latency_ms=3,
    )
    metrics = result.metrics()
    assert metrics == {
        "status": "optimized",
        "reason": "reduced code context",
        "original_tokens": 10,
        "optimized_tokens": 4,
        "tokens_saved": 6,
        "latency_ms": 3,
    }
    # content is intentionally excluded from metrics
    assert "messages" not in metrics


# ---------------------------------------------------------------------------
# _dedupe_lines
# ---------------------------------------------------------------------------
def test_dedupe_lines_no_duplicates_unchanged() -> None:
    text = "alpha\nbeta\ngamma"
    assert _dedupe_lines(text) == "alpha\nbeta\ngamma"


def test_dedupe_lines_removes_repeats_and_adds_marker() -> None:
    text = "same\nsame\nsame\nother"
    out = _dedupe_lines(text)
    lines = out.splitlines()
    # First occurrence kept, two repeats dropped.
    assert lines[0] == "same"
    assert lines[1] == "other"
    assert lines[-1] == "[Byte removed 2 repeated context lines]"


def test_dedupe_lines_blank_lines_preserved_and_not_counted() -> None:
    # Blank lines are never deduped nor counted as repeats.
    text = "x\n\n\ny"
    out = _dedupe_lines(text)
    assert "[Byte removed" not in out
    assert out == "x\n\n\ny"


def test_dedupe_lines_strips_trailing_whitespace() -> None:
    out = _dedupe_lines("keep   \nnext\t")
    assert out == "keep\nnext"


def test_dedupe_lines_ignores_leading_whitespace_when_matching() -> None:
    # "  dup" and "dup" normalize to the same stripped value.
    text = "dup\n  dup"
    out = _dedupe_lines(text)
    assert out.splitlines()[-1] == "[Byte removed 1 repeated context lines]"


# ---------------------------------------------------------------------------
# _trim_terminal_blocks
# ---------------------------------------------------------------------------
def test_trim_terminal_blocks_small_block_untouched() -> None:
    block = "```bash\nline1\nline2\n```"
    assert _trim_terminal_blocks(block) == block


def test_trim_terminal_blocks_large_block_trimmed_with_lang() -> None:
    body = "\n".join(f"line{i}" for i in range(300))
    text = f"```python\n{body}\n```"
    out = _trim_terminal_blocks(text, max_lines=10)
    assert "[Byte kept the first and last terminal lines]" in out
    assert out.startswith("```python\n")
    assert out.rstrip().endswith("```")
    # Trimmed output must be shorter than the original.
    assert len(out) < len(text)


def test_trim_terminal_blocks_large_block_no_lang() -> None:
    body = "\n".join(f"row{i}" for i in range(300))
    text = f"```\n{body}\n```"
    out = _trim_terminal_blocks(text, max_lines=10)
    assert "[Byte kept the first and last terminal lines]" in out
    # No language label leaks into the fence header.
    assert out.startswith("```\n")


def test_trim_terminal_blocks_text_without_fence_unchanged() -> None:
    text = "just prose with no code fences at all"
    assert _trim_terminal_blocks(text) == text


# ---------------------------------------------------------------------------
# _budget_context
# ---------------------------------------------------------------------------
def test_budget_context_non_positive_max_returns_input() -> None:
    assert _budget_context("anything", 0) == "anything"
    assert _budget_context("anything", -5) == "anything"


def test_budget_context_under_budget_unchanged() -> None:
    assert _budget_context("short", 100) == "short"


def test_budget_context_exact_length_unchanged() -> None:
    text = "abcd"
    assert _budget_context(text, len(text)) == text


def test_budget_context_over_budget_keeps_head_and_tail() -> None:
    text = "H" * 50 + "M" * 50 + "T" * 50
    out = _budget_context(text, 30)
    assert "[Byte kept the most relevant beginning and ending context]" in out
    assert out.startswith("H")
    assert out.rstrip().endswith("T")
    # Middle filler should be dropped from the result body.
    assert "M" * 50 not in out


# ---------------------------------------------------------------------------
# _external_optimize
# ---------------------------------------------------------------------------
def test_external_optimize_missing_binary_returns_input() -> None:
    # A path that does not exist short-circuits before any subprocess call.
    assert _external_optimize("hello", "Z:/does/not/exist/binary.exe", 100) == "hello"


def test_external_optimize_directory_path_returns_input(tmp_path: Path) -> None:
    # Existing path that is a directory (not a file) must be rejected.
    assert _external_optimize("hello", str(tmp_path), 100) == "hello"


def _make_fake_binary(tmp_path: Path) -> Path:
    binary = tmp_path / "tool.exe"
    binary.write_text("fake", encoding="utf-8")
    return binary


def test_external_optimize_success_reduces_and_budgets(tmp_path: Path) -> None:
    binary = _make_fake_binary(tmp_path)
    original = "X" * 200
    reduced = "Y" * 60  # shorter than original
    completed = subprocess.CompletedProcess(args=[], returncode=0, stdout=reduced, stderr="")
    with mock.patch(f"{MODULE}.subprocess.run", return_value=completed) as run_mock:
        out = _external_optimize(original, str(binary), 30)
    # External output was accepted, then budgeted down to <= the head/tail form.
    assert "[Byte kept the most relevant beginning and ending context]" in out
    assert out.startswith("Y")
    # The disabled-telemetry env var is injected into the subprocess call.
    _, kwargs = run_mock.call_args
    assert kwargs["env"]["RT" + "K_TELEMETRY_DISABLED"] == "1"
    assert kwargs["check"] is False


def test_external_optimize_success_under_budget_returns_reduced(tmp_path: Path) -> None:
    binary = _make_fake_binary(tmp_path)
    original = "X" * 200
    reduced = "shorter output"
    completed = subprocess.CompletedProcess(args=[], returncode=0, stdout=reduced, stderr="")
    with mock.patch(f"{MODULE}.subprocess.run", return_value=completed):
        out = _external_optimize(original, str(binary), 1000)
    # Under budget: returned verbatim (stripped) with no budgeting marker.
    assert out == reduced


def test_external_optimize_nonzero_returncode_returns_input(tmp_path: Path) -> None:
    binary = _make_fake_binary(tmp_path)
    completed = subprocess.CompletedProcess(args=[], returncode=1, stdout="tiny", stderr="boom")
    with mock.patch(f"{MODULE}.subprocess.run", return_value=completed):
        out = _external_optimize("original-text", str(binary), 100)
    assert out == "original-text"


def test_external_optimize_output_not_shorter_returns_input(tmp_path: Path) -> None:
    binary = _make_fake_binary(tmp_path)
    original = "abc"
    completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="abcdef-longer", stderr="")
    with mock.patch(f"{MODULE}.subprocess.run", return_value=completed):
        out = _external_optimize(original, str(binary), 100)
    assert out == original


def test_external_optimize_empty_output_returns_input(tmp_path: Path) -> None:
    binary = _make_fake_binary(tmp_path)
    completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="   ", stderr="")
    with mock.patch(f"{MODULE}.subprocess.run", return_value=completed):
        out = _external_optimize("original-text", str(binary), 100)
    assert out == "original-text"


def test_external_optimize_subprocess_raises_returns_input(tmp_path: Path) -> None:
    binary = _make_fake_binary(tmp_path)
    with mock.patch(
        f"{MODULE}.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd="tool", timeout=2.0),
    ):
        out = _external_optimize("original-text", str(binary), 100)
    assert out == "original-text"


def test_external_optimize_strips_quotes_from_path(tmp_path: Path) -> None:
    binary = _make_fake_binary(tmp_path)
    quoted = f'  "{binary}"  '
    completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="tiny", stderr="")
    with mock.patch(f"{MODULE}.subprocess.run", return_value=completed) as run_mock:
        out = _external_optimize("original-text-long", quoted, 100)
    assert out == "tiny"
    # The command's first token is the de-quoted binary path.
    command = run_mock.call_args[0][0]
    assert command[0] == str(binary)
    assert command[1] == "read"


def test_external_optimize_cleans_up_temp_file(tmp_path: Path) -> None:
    binary = _make_fake_binary(tmp_path)
    captured: dict[str, str] = {}

    def fake_run(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        # command == [binary, "read", <temp>, "-l", "aggressive"]
        captured["temp"] = command[2]
        return subprocess.CompletedProcess(args=command, returncode=1, stdout="", stderr="")

    with mock.patch(f"{MODULE}.subprocess.run", side_effect=fake_run):
        _external_optimize("payload", str(binary), 100)
    # The temp file handed to the subprocess must be removed afterwards.
    assert captured["temp"]
    assert not Path(captured["temp"]).exists()


# ---------------------------------------------------------------------------
# optimize_code_context_messages
# ---------------------------------------------------------------------------
def test_optimize_disabled_returns_passthrough_metadata() -> None:
    messages = [{"role": "user", "content": "hello world"}]
    result = optimize_code_context_messages(
        messages, enabled=False, max_chars=100, context_kind="code"
    )
    assert result.status == "disabled"
    assert result.reason == "disabled"
    assert result.messages is messages
    assert result.tokens_saved == 0
    assert result.latency_ms == 0
    assert result.original_tokens == result.optimized_tokens > 0


def test_optimize_non_code_context_skipped() -> None:
    messages = [{"role": "user", "content": "some prose"}]
    result = optimize_code_context_messages(
        messages, enabled=True, max_chars=100, context_kind="chat"
    )
    assert result.status == "skipped"
    assert result.reason == "not code context"
    assert result.tokens_saved == 0
    assert result.messages is messages


def test_optimize_passthrough_when_no_reduction() -> None:
    messages = [{"role": "user", "content": "tiny unique line"}]
    result = optimize_code_context_messages(
        messages, enabled=True, max_chars=10000, context_kind="code"
    )
    assert result.status == "passthrough"
    assert result.reason == "no reduction needed"
    assert result.tokens_saved == 0
    # Content is unchanged so the message round-trips.
    assert result.messages[0]["content"] == "tiny unique line"


def test_optimize_reduces_duplicated_code_context() -> None:
    repeated = "\n".join(["duplicate code line"] * 40)
    messages = [{"role": "user", "content": repeated}]
    result = optimize_code_context_messages(
        messages, enabled=True, max_chars=10000, context_kind="code"
    )
    assert result.status == "optimized"
    assert result.reason == "reduced code context"
    assert result.tokens_saved > 0
    assert result.optimized_tokens < result.original_tokens
    assert result.latency_ms >= 0
    assert "[Byte removed" in result.messages[0]["content"]


def test_optimize_handles_missing_and_none_content() -> None:
    messages = [{"role": "user"}, {"role": "assistant", "content": None}]
    result = optimize_code_context_messages(
        messages, enabled=True, max_chars=100, context_kind="code"
    )
    # No content anywhere -> nothing to optimize -> passthrough.
    assert result.status == "passthrough"
    assert result.original_tokens == 0
    assert result.optimized_tokens == 0
    # Normalized empty-string content is written back.
    assert result.messages[0]["content"] == ""
    assert result.messages[1]["content"] == ""


def test_optimize_with_binary_applies_external_reduction() -> None:
    # Content that won't be reduced by the internal passes alone (unique short),
    # but the external optimizer trims it further.
    messages = [{"role": "user", "content": "alpha beta gamma delta epsilon"}]
    reduced = "alpha"
    completed = subprocess.CompletedProcess(args=[], returncode=0, stdout=reduced, stderr="")
    with mock.patch(f"{MODULE}.Path") as path_cls, mock.patch(
        f"{MODULE}.subprocess.run", return_value=completed
    ):
        fake_path = path_cls.return_value
        fake_path.exists.return_value = True
        fake_path.is_file.return_value = True
        fake_path.__str__.return_value = "/fake/tool"  # type: ignore[attr-defined]
        result = optimize_code_context_messages(
            messages,
            enabled=True,
            max_chars=10000,
            context_kind="code",
            binary_path="/fake/tool",
        )
    assert result.status == "optimized"
    assert result.messages[0]["content"] == "alpha"
    assert result.tokens_saved > 0


def test_optimize_with_binary_no_change_keeps_internal_result() -> None:
    # External optimizer returns identical content (no improvement); the
    # internal result is retained unchanged.
    messages = [{"role": "user", "content": "unique single line"}]
    same = "unique single line"
    completed = subprocess.CompletedProcess(args=[], returncode=0, stdout=same, stderr="")
    with mock.patch(f"{MODULE}.Path") as path_cls, mock.patch(
        f"{MODULE}.subprocess.run", return_value=completed
    ):
        fake_path = path_cls.return_value
        fake_path.exists.return_value = True
        fake_path.is_file.return_value = True
        fake_path.__str__.return_value = "/fake/tool"  # type: ignore[attr-defined]
        result = optimize_code_context_messages(
            messages,
            enabled=True,
            max_chars=10000,
            context_kind="code",
            binary_path="/fake/tool",
        )
    # Output not shorter than input -> external rejected -> passthrough.
    assert result.status == "passthrough"
    assert result.messages[0]["content"] == "unique single line"
