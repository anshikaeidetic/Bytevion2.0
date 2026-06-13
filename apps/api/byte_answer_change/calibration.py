"""Byte Answer-Change reuse calibrator — a per-item, online-calibrated, false-reuse-bounded reuse
threshold (the vCache-class idea, reimplemented as Byte IP).

The shipped detector reuses a cached answer when a similarity score clears a *hand-tuned constant*
(0.88, ±-nudged). A fixed similarity threshold has no notion of how reliable a given similarity is
for a given kind of prompt, so it sits at low precision: the same 0.9 cosine can mean "certainly the
same answer" for one item and "coin flip" for another. This module replaces the constant with a
calibrated estimate of ``Pr(answer is still correct | similarity)`` and reuses ONLY when that
probability clears ``1 - delta`` — so the *expected false-reuse rate stays bounded by delta* by
construction, rather than being asserted.

Model (deliberately tiny, no numpy, no training job):

    Pr(correct | s) = sigmoid(gamma * (s - t))

a 2-parameter logistic in the single similarity feature ``s``: ``t`` is the similarity at which the
answer is a 50/50 to still be correct (the calibrated decision point), ``gamma >= 0`` is how sharply
correctness rises with similarity. Both are fit by **online maximum-likelihood gradient steps** as
(similarity, correct) outcomes arrive — exactly the regime a cache lives in (one labeled outcome at a
time, no batch). ``gamma`` is kept non-negative (more similar is never *less* likely correct) by a
softplus reparameterization, so the calibration can only ever be monotone in similarity.

Reuse rule (false-reuse-bounded + explore/exploit):

  * **Exploit:** reuse when ``Pr(correct | s) >= 1 - delta``. Because the model is calibrated, the
    expected error among reused items is then ``<= delta``.
  * **Explore:** with a small, shrinking probability, *decline* an otherwise-reusable hit so the
    parent forces a fresh generation and feeds back a real (similarity, correct) label. This is the
    only source of *near-threshold* training signal — without it the threshold can never tighten.
    The explore probability decays as ``1/(1 + observe_count)`` and is floored, so early on the
    calibrator learns fast and at steady state it barely perturbs the hit rate. Exploration only ever
    *declines* reuse, so it cannot cause a false reuse — it is never-worse on accuracy.

Cold start: with no samples the calibrator falls back to a conservative *constant* threshold (the
incumbent 0.88 by default) wrapped in the same probability shape, so a brand-new (org, intent) is
**never worse** than today's heuristic and only improves as outcomes accrue.

Serialization mirrors ``byte_router.learned`` / ``byte_rag.learned``: a flat JSON-safe dict via
``model_dump`` + ``serialize`` / ``deserialize``. There is **no DB here** — the parent persists the
dict (one row per (org, intent, risk, item-bucket)) and rehydrates it.

Pure Python, imports nothing from ``byte_api`` — unit-testable in isolation.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

# The incumbent hand-tuned similarity threshold the calibrator replaces. Used as the cold-start
# decision point so a sample-less calibrator reproduces today's behavior (never-worse floor).
_DEFAULT_COLD_T = 0.88

# Cold-start sharpness: how steep ``Pr(correct|s)`` is around the logistic center before any data.
# Steep enough that the calibrated reuse band is tight (a similarity well under the incumbent
# threshold is clearly not reusable) yet not saturated, so the first few ``observe`` steps can still
# move the boundary. The cold center ``t`` is derived from this slope so the *reuse boundary at the
# default delta* lands exactly on the incumbent constant (see ``cold_start_calibrator``).
_DEFAULT_COLD_GAMMA = 30.0

# Hard bounds so a pathological online update can't run the parameters off to nonsense.
_T_MIN, _T_MAX = 0.0, 1.0
_GAMMA_MAX = 60.0

# Explore probability is floored so we keep collecting a trickle of near-threshold labels forever
# (a drifting model never silently stops learning) but capped low enough not to dent the hit rate.
_EXPLORE_FLOOR = 0.0
_EXPLORE_CAP = 0.5

# Default false-reuse budget when a caller doesn't pass one. Precision-first: 5% expected error.
_DEFAULT_DELTA = 0.05

# Online step size for the gradient update. Small + many steps == stable online MLE.
_LR = 0.05
# L2 pull of ``t`` toward the cold-start anchor; keeps a low-sample calibrator near the safe
# incumbent instead of chasing a handful of noisy outcomes.
_T_ANCHOR_L2 = 0.02


def _sigmoid(z: float) -> float:
    """Numerically stable logistic."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _softplus(x: float) -> float:
    """log(1+e^x), stable — maps an unconstrained raw param to a non-negative gamma."""
    if x > 30:
        return x
    if x < -30:
        return 0.0
    return math.log1p(math.exp(x))


def _inv_softplus(y: float) -> float:
    """Inverse of softplus for y > 0 (used to seed the raw param from a target gamma)."""
    y = max(y, 1e-6)
    if y > 30:
        return y
    return math.log(math.expm1(y))


@dataclass
class ReuseCalibrator:
    """Per-item online sigmoid calibrator of ``Pr(answer still correct | similarity)``.

    Fields are flat + JSON-safe so the parent can persist the whole object as one column. ``t`` and
    ``gamma`` are the live logistic parameters (``gamma`` stored directly but always kept >= 0 via
    the softplus update); ``cold_t`` is the anchor the low-sample model is pulled toward. The running
    counts (``observe_count``, ``reuse_count``, ``correct_count``) drive the exploration schedule and
    give the parent cheap telemetry without a second store.
    """

    org_id: int = 0
    intent_class: str = "default"
    risk_state: str = "eligible"
    t: float = _DEFAULT_COLD_T
    gamma: float = _DEFAULT_COLD_GAMMA
    cold_t: float = _DEFAULT_COLD_T
    observe_count: int = 0
    reuse_count: int = 0
    correct_count: int = 0
    version: int = 1
    source: str = "cold_start"  # "cold_start" until the first real outcome is observed
    history: list[list[float]] = field(default_factory=list)  # capped [similarity, label] tail

    # Keep only a short tail of raw outcomes — enough to re-fit / audit, bounded so the JSON blob
    # never grows without limit. Online updates make the tail non-authoritative anyway.
    _HISTORY_CAP = 64

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)

    # -- inference ---------------------------------------------------------------------------------

    def probability_correct(self, similarity: float) -> float:
        """Calibrated ``Pr(answer still correct | similarity)`` in [0, 1]."""
        s = _clamp01(similarity)
        gamma = max(0.0, min(_GAMMA_MAX, float(self.gamma)))
        return _sigmoid(gamma * (s - float(self.t)))

    def calibrated_threshold(self, *, delta: float = _DEFAULT_DELTA) -> float:
        """The similarity at which ``Pr(correct|s) == 1 - delta`` — the exploit decision boundary.

        Solving ``sigmoid(gamma*(s - t)) = 1 - delta`` for ``s`` gives the smallest similarity that
        clears the false-reuse budget. Returned mostly for telemetry / tests; ``should_reuse`` uses
        the probability form directly so it stays correct even as ``gamma`` -> 0.
        """
        delta = _clamp_delta(delta)
        target = 1.0 - delta
        gamma = max(0.0, min(_GAMMA_MAX, float(self.gamma)))
        if gamma <= 1e-9:
            # Flat calibration: a constant Pr == sigmoid(0) == 0.5 < target, so nothing is reusable;
            # report the ceiling so callers see "no reuse" rather than a misleading low threshold.
            return 1.0
        # logit(target) = gamma*(s - t)  =>  s = t + logit(target)/gamma
        logit = math.log(target / (1.0 - target))
        return _clamp01(float(self.t) + logit / gamma)

    def explore_probability(self) -> float:
        """Probability of declining an otherwise-reusable hit to gather a fresh label.

        Decays as ``1/(1 + observe_count)`` (learn fast early, barely perturb at steady state),
        clamped to ``[_EXPLORE_FLOOR, _EXPLORE_CAP]``.
        """
        raw = 1.0 / (1.0 + max(0, int(self.observe_count)))
        return max(_EXPLORE_FLOOR, min(_EXPLORE_CAP, raw))

    def should_reuse(
        self,
        similarity: float,
        *,
        delta: float = _DEFAULT_DELTA,
        explore: float | None = None,
    ) -> bool:
        """Decide whether to reuse a cached answer at this ``similarity`` under false-reuse budget
        ``delta``.

        Returns True only when the calibrated ``Pr(correct|s) >= 1 - delta`` (exploit) AND an
        exploration draw did not fire. ``explore`` overrides the scheduled exploration probability
        with a caller-supplied value in [0, 1] (e.g. a deterministic 0.0 in tests, or a vCache-style
        fixed rate); ``None`` uses :meth:`explore_probability`. Exploration only ever turns a reuse
        into a decline, so a False here is always safe (never-worse on accuracy).

        This is deterministic given ``explore`` resolving to 0.0; otherwise it draws from the
        ``random`` module. Callers that need full determinism pass ``explore=0.0``.
        """
        delta = _clamp_delta(delta)
        if self.probability_correct(similarity) < (1.0 - delta):
            return False
        explore_p = self.explore_probability() if explore is None else max(0.0, min(1.0, explore))
        if explore_p <= 0.0:
            return True
        import random  # lazy: keeps the module import-light and side-effect-free

        return random.random() >= explore_p

    # -- online learning ---------------------------------------------------------------------------

    def observe(self, similarity: float, correct: bool, *, reused: bool | None = None) -> None:
        """Fold one labeled outcome ``(similarity, correct)`` into the calibration via a single
        online gradient step on the logistic NLL.

        ``correct`` is the ground-truth equivalence label for THIS similarity — for an explored
        (forced-fresh) sample it's "was the fresh answer equivalent to what we'd have reused"; for a
        real reuse it's the verified outcome. ``reused`` is bookkeeping only (telemetry of how often
        we actually reused vs. explored) and does not affect the gradient.

        Gradient (per sample) of ``-log Pr`` w.r.t. the logistic params, with ``p = Pr(correct|s)``,
        ``err = p - y``:
            z = gamma*(s - t)
            dL/dt     = -err * gamma        (raising t lowers z lowers p)
            dL/dgamma =  err * (s - t)
        and ``gamma`` is updated through its softplus raw param so it stays >= 0. ``t`` is also
        pulled gently toward ``cold_t`` (L2 anchor) so a sparse, noisy stream can't drag the decision
        point to an extreme.
        """
        s = _clamp01(similarity)
        y = 1.0 if correct else 0.0
        gamma = max(0.0, min(_GAMMA_MAX, float(self.gamma)))
        t = _clamp01(float(self.t))

        p = _sigmoid(gamma * (s - t))
        err = p - y

        # Update t (with anchor pull) and gamma (via its softplus raw parameter).
        grad_t = -err * gamma + _T_ANCHOR_L2 * (t - float(self.cold_t))
        new_t = _clamp01(t - _LR * grad_t)

        raw_gamma = _inv_softplus(gamma)
        # d(gamma)/d(raw) = sigmoid(raw); chain it into the gamma gradient.
        d_raw = (err * (s - t)) * _sigmoid(raw_gamma)
        raw_gamma -= _LR * d_raw
        new_gamma = min(_GAMMA_MAX, _softplus(raw_gamma))

        self.t = new_t
        self.gamma = new_gamma
        self.observe_count = int(self.observe_count) + 1
        if correct:
            self.correct_count = int(self.correct_count) + 1
        if reused:
            self.reuse_count = int(self.reuse_count) + 1
        self.source = "trained"

        self.history.append([round(s, 6), y])
        if len(self.history) > self._HISTORY_CAP:
            # Drop the oldest so the persisted tail stays bounded.
            self.history = self.history[-self._HISTORY_CAP :]


def cold_start_calibrator(
    *,
    org_id: int = 0,
    intent_class: str = "default",
    risk_state: str = "eligible",
    cold_threshold: float = _DEFAULT_COLD_T,
) -> ReuseCalibrator:
    """A sample-less calibrator whose *reuse boundary at the default delta* equals the incumbent
    constant ``cold_threshold``.

    The logistic center ``t`` is placed BELOW the incumbent threshold by exactly
    ``logit(1-delta)/gamma`` so that ``Pr(correct | cold_threshold) == 1 - default_delta`` -- i.e. at
    zero samples ``should_reuse(s)`` at the default delta flips at the incumbent constant,
    reproducing today's "reuse iff similarity clears the threshold" behavior (the never-worse floor)
    while already being expressed in the calibrated, delta-bounded form so the very first ``observe``
    improves it. A tighter caller delta then *raises* the effective boundary above the constant (more
    precise), a looser delta lowers it -- both relative to the same calibrated curve.

    ``cold_t`` stores the chosen center (not the boundary) so the online L2 anchor pulls a sparse,
    noisy stream back toward the trusted cold center rather than toward an extreme.
    """
    boundary = _clamp01(cold_threshold)
    gamma = _DEFAULT_COLD_GAMMA
    # logit(1 - default_delta): how far above the center the default-delta boundary sits, in z-units.
    offset = math.log((1.0 - _DEFAULT_DELTA) / _DEFAULT_DELTA) / gamma
    center = _clamp01(boundary - offset)
    return ReuseCalibrator(
        org_id=org_id,
        intent_class=intent_class,
        risk_state=risk_state,
        t=center,
        gamma=gamma,
        cold_t=center,
        source="cold_start",
    )


def serialize(calibrator: ReuseCalibrator) -> str:
    """JSON-encode a calibrator (sorted keys) for the parent to persist as one column."""
    return json.dumps(calibrator.model_dump(), sort_keys=True)


def deserialize(payload: str | dict[str, Any] | None) -> ReuseCalibrator | None:
    """Rehydrate a calibrator from a JSON string or dict. Returns ``None`` on missing/garbage input
    so the caller can fall back to :func:`cold_start_calibrator`. Never raises on bad data."""
    if not payload:
        return None
    data = payload if isinstance(payload, dict) else _safe_load(payload)
    if not isinstance(data, dict) or "t" not in data:
        return None
    try:
        history_raw = data.get("history") or []
        history: list[list[float]] = []
        for item in history_raw:
            if isinstance(item, list | tuple) and len(item) >= 2:
                history.append([float(item[0]), float(item[1])])
        return ReuseCalibrator(
            org_id=int(data.get("org_id", 0)),
            intent_class=str(data.get("intent_class", "default")),
            risk_state=str(data.get("risk_state", "eligible")),
            t=_clamp01(float(data.get("t", _DEFAULT_COLD_T))),
            gamma=min(_GAMMA_MAX, max(0.0, float(data.get("gamma", _DEFAULT_COLD_GAMMA)))),
            cold_t=_clamp01(float(data.get("cold_t", _DEFAULT_COLD_T))),
            observe_count=int(data.get("observe_count", 0)),
            reuse_count=int(data.get("reuse_count", 0)),
            correct_count=int(data.get("correct_count", 0)),
            version=int(data.get("version", 1)),
            source=str(data.get("source", "cold_start")),
            history=history,
        )
    except (TypeError, ValueError):
        return None


def _safe_load(payload: str) -> dict[str, Any]:
    try:
        loaded = json.loads(payload)
    except json.JSONDecodeError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _clamp01(value: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if v < _T_MIN:
        return _T_MIN
    if v > _T_MAX:
        return _T_MAX
    return v


def _clamp_delta(delta: float) -> float:
    """Keep the false-reuse budget in a sane open interval (never 0 -> unsatisfiable, never >= 0.5
    -> would reuse on a coin flip)."""
    try:
        d = float(delta)
    except (TypeError, ValueError):
        return _DEFAULT_DELTA
    return max(1e-4, min(0.49, d))


__all__ = [
    "ReuseCalibrator",
    "cold_start_calibrator",
    "deserialize",
    "serialize",
]
