"""byte_image_measure unit tests — paired baseline dominance status logic."""

from __future__ import annotations

from byte_image.measure import _dominance_status, _hash_question, _signed_delta


def test_signed_delta_returns_none_when_either_side_missing() -> None:
    assert _signed_delta(1.0, None) is None
    assert _signed_delta(None, 1.0) is None


def test_signed_delta_returns_positive_when_byte_is_cheaper() -> None:
    # baseline 0.10, byte 0.06 → savings 0.04
    delta = _signed_delta(0.06, 0.10)
    assert delta is not None
    assert delta == pytest_approx(0.04)


def test_signed_delta_negative_when_byte_is_more_expensive() -> None:
    delta = _signed_delta(0.10, 0.06)
    assert delta is not None
    assert delta == pytest_approx(-0.04)


def test_dominance_win_requires_both_baselines_to_lose() -> None:
    status = _dominance_status(single_cost_delta=0.05, multi_cost_delta=0.02, accuracy_state="")
    assert status == "win"


def test_dominance_partial_win_when_only_one_baseline_loses() -> None:
    status = _dominance_status(single_cost_delta=0.05, multi_cost_delta=-0.02, accuracy_state="")
    assert status == "partial_win"


def test_dominance_loss_when_both_baselines_win() -> None:
    status = _dominance_status(single_cost_delta=-0.05, multi_cost_delta=-0.02, accuracy_state="")
    assert status == "loss"


def test_dominance_loss_when_accuracy_regressed_even_if_cheaper() -> None:
    status = _dominance_status(single_cost_delta=0.05, multi_cost_delta=0.02, accuracy_state="regressed")
    assert status == "loss"


def test_dominance_neutral_when_baselines_unmeasured() -> None:
    status = _dominance_status(single_cost_delta=None, multi_cost_delta=None, accuracy_state="")
    assert status == "neutral"


def test_dominance_loss_when_single_measured_delta_is_negative() -> None:
    # A one-sided MEASURED loss is a loss, never neutral.
    assert _dominance_status(single_cost_delta=-0.03, multi_cost_delta=None, accuracy_state="") == "loss"
    assert _dominance_status(single_cost_delta=None, multi_cost_delta=-0.03, accuracy_state="") == "loss"


def test_dominance_partial_win_when_one_baseline_unmeasured_other_wins() -> None:
    # With only one baseline measured we cannot claim a full win regardless
    # of how positive that one delta is -- the unmeasured baseline could
    # have lost. `partial_win` is the honest verdict.
    status = _dominance_status(single_cost_delta=0.05, multi_cost_delta=None, accuracy_state="")
    assert status == "partial_win"
    status = _dominance_status(single_cost_delta=None, multi_cost_delta=0.05, accuracy_state="")
    assert status == "partial_win"


def test_hash_question_is_case_and_whitespace_insensitive() -> None:
    assert _hash_question("  What is THIS  ") == _hash_question("what is this")
    assert _hash_question("a") != _hash_question("b")


def pytest_approx(expected: float, tol: float = 1e-9) -> object:
    """Tiny inline tolerance helper so we don't pull in pytest.approx for one line."""

    class _Approx:
        def __eq__(self, other: object) -> bool:
            return isinstance(other, int | float) and abs(float(other) - expected) <= tol

        def __repr__(self) -> str:
            return f"approx({expected})"

    return _Approx()
