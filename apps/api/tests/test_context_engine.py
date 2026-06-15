"""byte_context_engine purity tests: kind detection, crush strategies, trim plans, turn deltas, crush economics."""

from __future__ import annotations

import json

from byte_context_engine import (
    HANDLE_LINE,
    crush_decision,
    crush_payload,
    delta_turns,
    trim_history,
)


def _json_rows_payload(rows: int = 120) -> str:
    data = []
    for index in range(rows):
        row = {
            "id": index,
            "name": f"item-{index:04d}",
            "score": index * 0.5,
            "status": "error" if index == 77 else "ok",
            "note": "x" * 40,
        }
        if index == rows - 1:
            row["meta"] = {"region": {"cell": {"rack": 4, "slot": 9}}}
        data.append(row)
    return json.dumps(data)


def _jsonl_payload(rows: int = 150) -> str:
    lines = [
        json.dumps(
            {
                "event": f"step-{index}",
                "detail": "y" * 30,
                "code": 503 if index == 90 else 200,
                "message": "permission denied" if index == 90 else "fine",
            }
        )
        for index in range(rows)
    ]
    return "\n".join(lines)


def _log_payload(lines: int = 300) -> str:
    rows = [f"2026-06-12 10:{index // 60:02d}:{index % 60:02d} INFO step {index} completed in {index % 9} ms" for index in range(lines)]
    rows[150] = "2026-06-12 10:02:30 ERROR step 150 exploded with code 7"
    return "\n".join(rows)


def _repetitive_log_payload() -> str:
    burst = ["INFO heartbeat worker-alpha lease renewed green padding padding padding"] * 80
    rows = ["2026-06-12 09:00:00 INFO boot sequence started", *burst, "2026-06-12 09:05:00 ERROR lease renewal failed for worker-alpha"]
    rows.extend(f"2026-06-12 09:06:{index:02d} INFO drain step {index}" for index in range(40))
    return "\n".join(rows)


def _python_payload() -> str:
    blocks = ['"""Inventory reconciliation helpers."""', "", "import json", "import os", "", ""]
    for index in range(10):
        blocks.extend(
            [
                f"def reconcile_{index}(rows: list, factor: int = {index}) -> dict:",
                f'    """Reconcile batch {index} against the ledger."""',
                "    base = {key: factor for key in rows}",
                f"    scaled = {{key: value * {index} for key, value in base.items()}}",
                "    capped = {key: min(value, 100) for key, value in scaled.items()}",
                "    return capped",
                "",
                "",
            ]
        )
    blocks.extend(
        [
            "class LedgerEngine:",
            '    """Coordinates reconciliation passes."""',
            "",
            "    @staticmethod",
            "    def advance(cursor: int, steps: int) -> int:",
            '        """Advance the reconciliation cursor."""',
            "        value = cursor",
            "        for _ in range(steps):",
            "            value += 1",
            "        return value",
            "",
        ]
    )
    return "\n".join(blocks)


def _javascript_payload() -> str:
    blocks = ["import { ledger } from './ledger';", ""]
    for index in range(40):
        blocks.extend(
            [
                f"export function reconcile{index}(rows) {{",
                "  rows.sort();",
                f"  return rows.length + {index};",
                "}",
                "",
            ]
        )
    return "\n".join(blocks)


def test_json_rows_crush_digest_and_salient_rows_survive() -> None:
    result = crush_payload(_json_rows_payload())
    assert result.status == "crushed"
    assert result.kind == "json"
    first_line = result.text.splitlines()[0]
    assert first_line.startswith("json rows=120 schema={")
    assert "id:int" in first_line
    assert "name:str" in first_line
    assert "score:float" in first_line
    assert "stats " in result.text
    assert "id=0..119" in result.text
    assert "score=0.0..59.5" in result.text
    assert result.text.count('"id":') == 7
    assert '"id":4' in result.text
    assert '"id":6' not in result.text
    assert '"id":77' in result.text
    assert '"error"' in result.text
    assert '"id":119' in result.text
    assert '"cell":"{...2 keys}"' in result.text
    assert "rows elided" in result.text
    assert result.handle_line == HANDLE_LINE
    # One shared marker shape (engine + byte_recall toolspace import it); crushed body stays recallable.
    assert result.handle_line == "[byte-archived:{handle}] full content via byte_recall"
    assert result.crushed_tokens < result.original_tokens


def test_jsonl_detected_as_json_and_salient_line_survives() -> None:
    result = crush_payload(_jsonl_payload())
    assert result.status == "crushed"
    assert result.kind == "json"
    assert result.text.splitlines()[0].startswith("json rows=150 schema={")
    assert "permission denied" in result.text
    assert '"code":503' in result.text
    assert '"event":"step-149"' in result.text


def test_log_crush_keeps_error_with_context_head_and_tail() -> None:
    result = crush_payload(_log_payload())
    assert result.status == "crushed"
    assert result.kind == "log"
    assert "ERROR step 150 exploded" in result.text
    assert "step 148 completed" in result.text
    assert "step 149 completed" in result.text
    assert "step 151 completed" in result.text
    assert "step 152 completed" in result.text
    assert "step 0 completed" in result.text
    assert "step 299 completed" in result.text
    assert "step 100 completed" not in result.text
    assert "lines elided" in result.text
    assert result.handle_line == HANDLE_LINE


def test_log_crush_collapses_near_identical_runs() -> None:
    result = crush_payload(_repetitive_log_payload())
    assert result.status == "crushed"
    assert result.kind == "log"
    assert "(x80)" in result.text
    assert result.text.count("heartbeat worker-alpha") == 1
    assert "ERROR lease renewal failed" in result.text
    assert "drain step 39" in result.text


def test_python_code_crush_keeps_skeleton_drops_bodies() -> None:
    result = crush_payload(_python_payload())
    assert result.status == "crushed"
    assert result.kind == "code"
    assert '"""Inventory reconciliation helpers."""' in result.text
    assert "import json" in result.text
    assert "import os" in result.text
    signature = next(line for line in result.text.splitlines() if line.startswith("def reconcile_3("))
    assert signature.endswith(" -> dict:")
    assert '"""Reconcile batch 3 against the ledger."""' in result.text
    assert "class LedgerEngine:" in result.text
    assert "    @staticmethod" in result.text
    assert "    def advance(cursor: int, steps: int) -> int:" in result.text
    assert '"""Advance the reconciliation cursor."""' in result.text
    assert "..." in result.text
    assert "for key, value in base.items()" not in result.text
    assert "value += 1" not in result.text
    assert result.handle_line == HANDLE_LINE


def test_non_python_code_crush_keeps_declarations_and_braces() -> None:
    result = crush_payload(_javascript_payload())
    assert result.status == "crushed"
    assert result.kind == "code"
    assert "import { ledger } from './ledger';" in result.text
    assert "export function reconcile7(rows) {" in result.text
    assert "rows.sort();" not in result.text
    lines = result.text.splitlines()
    assert "  ..." in lines
    assert "}" in lines
    assert result.crushed_tokens < result.original_tokens


def test_under_min_tokens_passthrough_returns_original_object() -> None:
    small = "exit code 0\nall 42 tests passed in 1.2s"
    result = crush_payload(small)
    assert result.status == "passthrough"
    assert result.text is small
    assert result.handle_line == ""
    assert result.original_tokens == result.crushed_tokens
    # Under the lowered adaptive crush floor (~120 tok at the 600 budget): a small log still
    # passes through verbatim — crushing only nets out once a body clears the per-turn budget.
    medium = "\n".join(f"2026-06-12 11:00:{index:02d} INFO warmup {index}" for index in range(12))
    outcome = crush_payload(medium)
    assert outcome.status == "passthrough"
    assert outcome.text is medium
    assert outcome.kind == "log"


def test_crush_is_deterministic_byte_identical() -> None:
    json_payload = _json_rows_payload()
    assert crush_payload(json_payload) == crush_payload(json_payload)
    assert crush_payload(json_payload).text == crush_payload(json_payload).text
    log_payload = _log_payload()
    assert crush_payload(log_payload).text == crush_payload(log_payload).text
    code_payload = _python_payload()
    assert crush_payload(code_payload).text == crush_payload(code_payload).text


def test_budget_tightening_shrinks_kept_rows_and_salient_survives() -> None:
    payload = _json_rows_payload(80)
    loose = crush_payload(payload)
    assert loose.status == "crushed"
    assert loose.text.count('"id":') == 7
    tight = crush_payload(payload, budget_tokens=120)
    assert tight.status == "crushed"
    assert tight.text.count('"id":') == 3
    assert '"id":77' in tight.text
    assert '"error"' in tight.text
    assert tight.crushed_tokens < loose.crushed_tokens


def test_never_returns_crushed_text_larger_than_original() -> None:
    payload = "\n".join(f"error {index} happened during stage {index} of the pipeline run." for index in range(220))
    result = crush_payload(payload)
    assert result.kind == "text"
    assert result.status == "passthrough"
    assert result.text is payload
    assert result.handle_line == ""
    assert result.crushed_tokens == result.original_tokens


def test_text_crush_keeps_head_tail_and_salient_lines() -> None:
    sentences = [f"Paragraph {index} walks the deployment narrative in plain prose." for index in range(150)]
    sentences[60] = "The deploy hit a timeout while waiting on the gateway handshake."
    payload = "\n".join(sentences)
    result = crush_payload(payload)
    assert result.status == "crushed"
    assert result.kind == "text"
    assert "Paragraph 0 walks" in result.text
    assert "Paragraph 149 walks" in result.text
    assert "timeout while waiting" in result.text
    assert "Paragraph 80 walks" not in result.text
    assert result.handle_line == HANDLE_LINE


def test_trim_history_plans_sinks_recency_and_salience() -> None:
    messages = [{"role": "system" if index == 0 else "user", "content": f"message {index} " + "filler " * 30} for index in range(30)]
    messages[15] = {"role": "tool", "content": "Exception: kaboom in stage 15 " + "filler " * 30}
    snapshot = [dict(message) for message in messages]
    result = trim_history(messages, window_tokens=100)
    assert result.status == "planned"
    assert result.sink_count == 2
    assert result.recent_count == 6
    assert result.salient_indexes == (15,)
    assert result.keep_indexes == (0, 1, 15, 24, 25, 26, 27, 28, 29)
    assert 15 not in result.dropped_indexes
    assert len(result.dropped_indexes) == 21
    assert set(result.keep_indexes) | set(result.dropped_indexes) == set(range(30))
    assert set(result.keep_indexes) & set(result.dropped_indexes) == set()
    assert messages == snapshot


def test_trim_history_passthrough_under_window() -> None:
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    result = trim_history(messages, window_tokens=10_000)
    assert result.status == "passthrough"
    assert result.keep_indexes == (0, 1)
    assert result.dropped_indexes == ()
    assert result.sink_count == 2
    assert result.recent_count == 0


def test_delta_turns_extends_diverges_fresh() -> None:
    previous = [{"role": "user", "content": "build it"}, {"role": "assistant", "content": "done"}]
    extended = [*previous, {"role": "user", "content": "now test it"}, {"role": "assistant", "content": "testing"}]
    extends = delta_turns(previous, extended)
    assert extends.status == "extends"
    assert extends.shared_prefix_len == 2
    assert extends.delta == (extended[2], extended[3])
    diverged = delta_turns(previous, [{"role": "user", "content": "build it"}, {"role": "assistant", "content": "different"}])
    assert diverged.status == "diverges"
    assert diverged.shared_prefix_len == 1
    assert diverged.delta == ()
    fresh = delta_turns([], [{"role": "user", "content": "hello"}])
    assert fresh.status == "fresh"
    assert fresh.shared_prefix_len == 0
    assert fresh.delta == ()
    truncated = delta_turns(previous, previous[:1])
    assert truncated.status == "diverges"
    assert truncated.shared_prefix_len == 1


def test_crush_decision_first_send_versus_retroactive_penalty() -> None:
    first = crush_decision(10_000, 1_000, cached_ratio=0.25, prefix_cached_tokens=0)
    assert first.worth_it is True
    assert first.saved_residual_tokens == 9_000.0
    assert first.cache_break_penalty_tokens == 0.0
    retro = crush_decision(10_000, 1_000, cached_ratio=0.25, prefix_cached_tokens=200_000)
    assert retro.worth_it is False
    assert retro.saved_residual_tokens == 2_250.0
    assert retro.cache_break_penalty_tokens == 150_000.0
    big_win = crush_decision(50_000, 1_000, cached_ratio=0.5, prefix_cached_tokens=20_000)
    assert big_win.worth_it is True
    assert big_win.saved_residual_tokens == 24_500.0
    assert big_win.cache_break_penalty_tokens == 10_000.0
    noop = crush_decision(1_000, 1_000, cached_ratio=0.25, prefix_cached_tokens=0)
    assert noop.worth_it is False
