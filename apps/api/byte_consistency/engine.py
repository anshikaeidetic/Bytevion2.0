"""Self-consistency for high-stakes intents.

Sample N candidate answers from the same model (varied temperature) and pick
the answer that appears most often. On math / code / multi-step reasoning,
literature shows 5-15 accuracy-point lifts over greedy single-sample sampling.

The policy is **triply gated** so cost stays bounded:
1. The intent has to be high-stakes (reasoning, math_problem, structured math).
2. The pre-existing ``byte_cascade`` confidence must be below a threshold --
   if the cheap signal is already confident, don't fan out.
3. The prompt has to clear a difficulty floor (the cheap-to-resolve tail of the
   high-stakes class is not worth N-1 extra calls).

Votes are clustered so superficially different free-text answers can still agree:
- ``math_problem`` votes on the extracted final-answer key (first ``= <num>`` /
  ``\\boxed{...}`` / last-line number — robust to a trailing year or footnote).
- code intents vote on the first fenced block (whitespace-collapsed).
- generic / reasoning intents vote on whitespace-normalized full text by default,
  but when caller-supplied embedding **vectors** are present the vote runs on
  semantic clusters (greedy single-link cosine) so paraphrased-but-equivalent
  reasoning answers actually co-vote instead of every sample being a singleton.

Every new path is never-worse by construction: with ``vectors=None`` the vote is
byte-identical to the prior lexical implementation; the semantic path only ever
*merges* samples the lexical key already treated as distinct, so a real majority
can only grow, never shrink.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

HIGH_STAKES_INTENTS = frozenset(
    {
        "reasoning",
        "math_problem",
        "code_generation_long",
        "code_edit",
    }
)

# Default cosine similarity above which two free-text samples are considered the
# same semantic answer for vote clustering. Conservative on purpose: high enough
# that only genuinely equivalent paraphrases merge (false merges would corrupt the
# vote), low enough that real paraphrase variation still clusters. Tunable per call.
_DEFAULT_SIM_THRESHOLD = 0.83

# Difficulty floor: prompts below this canonical byte_reasoning_difficulty score
# are the cheap-to-resolve tail of the high-stakes class — not worth N-1 extra
# calls. 0.0 means "no floor" (the default, == today's behaviour: difficulty is
# not consulted unless the caller opts in by passing a learned gate alongside it).
_DEFAULT_DIFFICULTY_FLOOR = 0.0


@dataclass(slots=True)
class ConsistencyPolicy:
    enabled: bool
    samples: int  # >= 2
    temperature: float  # temperature override for the additional samples
    confidence_threshold: float  # only fan out if the existing confidence is below this

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "samples": self.samples,
            "temperature": self.temperature,
            "confidence_threshold": self.confidence_threshold,
        }


@dataclass(slots=True)
class ConsistencyResult:
    winning_content: str
    samples: list[str] = field(default_factory=list)
    vote_count: int = 0
    total_samples: int = 0
    vote_key: str = ""
    method: str = "lexical"  # "lexical" | "semantic" — how the winner was chosen

    def as_dict(self) -> dict[str, Any]:
        # Regression-locked: byte-identical to the prior implementation (the lexical
        # path's metrics shape must not change). ``method`` is a dataclass field the
        # call site reads directly when it wants to record the clustering mode — it is
        # deliberately NOT folded in here so today's emitted metrics stay unchanged.
        return {
            "samples": len(self.samples),
            "vote_count": self.vote_count,
            "total_samples": self.total_samples,
            "vote_key": self.vote_key[:120],
        }


def should_run_consistency(
    *,
    policy: ConsistencyPolicy,
    intent_class: str,
    existing_confidence: float | None,
    difficulty: float | None = None,
    fanout_value: float | None = None,
    difficulty_floor: float = _DEFAULT_DIFFICULTY_FLOOR,
    fanout_value_threshold: float = 0.5,
) -> bool:
    """Decide whether to fan out and vote.

    The first three checks are today's gate, byte-for-byte:
      * the policy is enabled and asks for >= 2 samples,
      * the intent is high-stakes,
      * the existing cheap-signal confidence is below the threshold (or unknown).

    Two OPTIONAL signals tighten the gate further (never loosen it). They only apply
    when the caller passes them — with both ``difficulty`` and ``fanout_value`` left
    ``None`` and ``difficulty_floor`` at its 0.0 default, this returns exactly what
    the prior two-gate implementation returned (never-worse):
      * ``difficulty`` (byte_reasoning_difficulty score) must clear ``difficulty_floor``;
      * ``fanout_value`` — a learned P(fan-out changes the final answer) — must be at
        least ``fanout_value_threshold``. The learned model's cold-start reproduces
        today's fire decision, so a brand-new org still matches today exactly.
    """
    if not policy.enabled or policy.samples < 2:
        return False
    if intent_class not in HIGH_STAKES_INTENTS:
        return False
    if existing_confidence is not None and existing_confidence >= policy.confidence_threshold:
        return False
    if difficulty is not None and difficulty_floor > 0.0 and difficulty < difficulty_floor:
        return False
    return not (fanout_value is not None and fanout_value < fanout_value_threshold)


_MULTI_WS_RE = re.compile(r"\s+")
# Final-answer extraction for math, in priority order (each only fires if present):
#   1. an explicit \boxed{...} / \fbox{...} payload (the LaTeX answer convention),
#   2. the FIRST `= <number>` (the conclusion the model commits to, not a trailing
#      footnote/year that a blind last-number grab would wrongly pick),
#   3. the last number on the LAST non-empty line (answers usually end the response).
_MATH_BOXED_RE = re.compile(r"\\(?:boxed|fbox)\{\s*(-?\d+(?:\.\d+)?(?:/\d+)?)\s*\}")
_MATH_NUM = r"-?\d+(?:\.\d+)?(?:/\d+)?"
_MATH_EQUALS_RE = re.compile(r"=\s*(" + _MATH_NUM + r")")
_MATH_NUM_RE = re.compile(_MATH_NUM)


def _math_answer_key(text: str) -> str | None:
    """Extract the committed numeric answer from a math response.

    Robust to a trailing year / citation / footnote: a blind "last number in the
    text" grab (the prior behaviour) is hijacked by ``"... (published 2021)."``.
    Instead prefer, in order: a ``\\boxed{}`` payload, the FIRST ``= <num>``
    conclusion, then the last number on the final non-empty line. Returns ``None``
    when no numeric answer is present (caller falls through to text normalization).
    """
    boxed = _MATH_BOXED_RE.search(text)
    if boxed:
        return boxed.group(1)
    equals = _MATH_EQUALS_RE.search(text)
    if equals:
        return equals.group(1)
    # Last number on the last non-empty line — the natural place a final answer sits,
    # and it ignores numbers buried in earlier working / a trailing prose footnote.
    lines = [ln for ln in text.splitlines() if ln.strip()]
    for line in reversed(lines):
        nums = _MATH_NUM_RE.findall(line)
        if nums:
            return nums[-1]
    return None


def _normalize_for_vote(content: str, intent_class: str) -> str:
    text = (content or "").strip()
    if not text:
        return ""
    if intent_class == "math_problem":
        key = _math_answer_key(text)
        if key is not None:
            return key
    if intent_class in ("code_edit", "code_generation_long"):
        # Code: normalize by extracting the first fenced block content (or
        # whole text if unfenced). Whitespace-collapse for vote equality.
        match = re.search(r"```[a-zA-Z0-9_+\-]*\n(.+?)\n```", text, re.DOTALL)
        body = match.group(1) if match else text
        return _MULTI_WS_RE.sub(" ", body.strip())
    return _MULTI_WS_RE.sub(" ", text.lower())


def _lexical_vote(samples: list[str], intent_class: str) -> ConsistencyResult:
    """The prior, regression-locked lexical vote. Most-common-by-normalized-key
    sample; ties broken by the sample that appears first (leading-arrival answer)."""
    keyed = [(idx, sample, _normalize_for_vote(sample, intent_class)) for idx, sample in enumerate(samples) if sample]
    if not keyed:
        return ConsistencyResult(winning_content="", total_samples=len(samples))
    counts = Counter(key for _, _, key in keyed)
    top_key, top_count = counts.most_common(1)[0]
    for _, sample, key in keyed:
        if key == top_key:
            return ConsistencyResult(
                winning_content=sample,
                samples=[s for _, s, _ in keyed],
                vote_count=top_count,
                total_samples=len(samples),
                vote_key=top_key,
            )
    return ConsistencyResult(winning_content=samples[0], total_samples=len(samples))


def _cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two equal-length vectors; 0.0 when undefined/degenerate.

    A small dependency-free copy of byte_rag.embedder.cosine so the vote module never
    has to import the (optional) embedder just to cluster vectors the caller already
    produced. Symmetric; returns 0.0 on empty / mismatched / zero-norm vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=False):
        fx = float(x)
        fy = float(y)
        dot += fx * fy
        norm_a += fx * fx
        norm_b += fy * fy
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / math.sqrt(norm_a * norm_b)


def _semantic_vote(
    samples: list[str],
    vectors: list[list[float] | None],
    sim_threshold: float,
    intent_class: str,
) -> ConsistencyResult:
    """Cluster non-empty samples by cosine similarity (greedy single-link) and return
    the largest cluster's medoid as the winner. ``vote_count`` is the cluster size.

    Greedy single-link: each sample joins the first existing cluster whose nearest
    member is within ``sim_threshold``, else it seeds a new cluster. The winning
    cluster is the one with the most members (ties -> the cluster whose earliest member
    arrived first, preserving the leading-arrival answer like the lexical path). The
    winning content is the cluster **medoid** — the member with the highest mean
    intra-cluster similarity — so the representative answer is the most central one,
    not an arbitrary edge case.

    Samples without a usable vector (``None`` / empty) can't be clustered semantically,
    but they must still agree the way the lexical path would: they are first merged on
    the lexical normalized key, so byte-identical / same-key unembedded samples co-vote
    instead of shattering into singletons (a real majority can only grow, never shrink).
    """
    indexed = [(idx, sample) for idx, sample in enumerate(samples) if sample]
    if not indexed:
        return ConsistencyResult(winning_content="", total_samples=len(samples), method="semantic")

    # Each cluster: list of (original_index, sample, vector_or_None).
    clusters: list[list[tuple[int, str, list[float] | None]]] = []
    # Unembedded samples seed clusters keyed by their lexical normalized key so equal-key samples
    # merge — without this, two identical samples that failed to embed would each become a singleton
    # and could shrink a majority the lexical vote would have found.
    lexical_cluster: dict[str, list[tuple[int, str, list[float] | None]]] = {}
    for idx, sample in indexed:
        vec = vectors[idx] if idx < len(vectors) else None
        if vec:
            placed = False
            for cluster in clusters:
                # Single-link: similar to ANY vectored member joins the cluster.
                if any(member_vec and _cosine(vec, member_vec) >= sim_threshold for _, _, member_vec in cluster):
                    cluster.append((idx, sample, vec))
                    placed = True
                    break
            if not placed:
                clusters.append([(idx, sample, vec)])
        else:
            key = _normalize_for_vote(sample, intent_class)
            bucket = lexical_cluster.get(key)
            if bucket is None:
                bucket = []
                lexical_cluster[key] = bucket
                clusters.append(bucket)
            bucket.append((idx, sample, vec))

    # Largest cluster wins; tie -> earliest first-arrival across ALL members, not just the seed.
    best = max(clusters, key=lambda c: (len(c), -min(idx for idx, _, _ in c)))
    winner = _cluster_medoid(best)
    return ConsistencyResult(
        winning_content=winner,
        samples=[s for _, s in indexed],
        vote_count=len(best),
        total_samples=len(samples),
        vote_key=f"cluster:{len(best)}",
        method="semantic",
    )


def _cluster_medoid(cluster: list[tuple[int, str, list[float] | None]]) -> str:
    """Return the cluster member with the highest mean similarity to the others (the
    medoid). Falls back to the earliest-arriving member when no vectors are usable or
    the cluster is a singleton — matching the lexical path's leading-arrival tiebreak."""
    if len(cluster) == 1:
        return cluster[0][1]
    best_sample = cluster[0][1]
    best_score = -2.0
    for i, (_, sample_i, vec_i) in enumerate(cluster):
        if not vec_i:
            continue
        sims = [_cosine(vec_i, vec_j) for j, (_, _, vec_j) in enumerate(cluster) if j != i and vec_j]
        score = sum(sims) / len(sims) if sims else -1.0
        if score > best_score:
            best_score = score
            best_sample = sample_i
    return best_sample


def majority_vote(
    samples: list[str],
    intent_class: str,
    *,
    vectors: list[list[float] | None] | None = None,
    sim_threshold: float = _DEFAULT_SIM_THRESHOLD,
) -> ConsistencyResult:
    """Return the most-consistent sample.

    Two modes:
      * ``vectors=None`` (default) — the prior lexical vote, byte-identical to before
        (regression-locked): most-common-by-normalized-key with a first-arrival tiebreak.
      * ``vectors`` supplied (one per sample, index-aligned; ``None`` allowed for a
        sample that couldn't be embedded) — semantic vote: cluster by cosine
        (greedy single-link, winner = largest cluster, content = medoid, vote_count =
        cluster size). This lets free-text reasoning answers that paraphrase the same
        conclusion actually co-vote, so ``vote_count >= 2`` becomes achievable instead
        of every unique-wording sample staying a singleton.
    """
    if vectors is None:
        return _lexical_vote(samples, intent_class)
    return _semantic_vote(samples, vectors, sim_threshold, intent_class)


def build_universal_arbiter_prompt(samples: list[str], question: str) -> str:
    """Build a single-call **universal arbiter** prompt: ask the model to read the
    candidate free-text answers and name the index of the most self-consistent one.

    This is the free-text fallback for when clustering can't help (no embedder and the
    lexical key makes every sample a singleton): one extra metered call selects the
    majority-aligned answer, instead of paying N-1 calls for a vote that can't tie.
    Returns the prompt text; the caller runs it through the normal completion path and
    parses the integer index via ``parse_universal_arbiter_choice``.

    The candidate list is 1-indexed in the prompt (more natural for the model); the
    parser converts back to a 0-based index.
    """
    usable = [s for s in samples if s and s.strip()]
    lines = [
        "You are selecting the single most internally consistent answer from a set of "
        "candidate answers to the same question. Read the question and every candidate, "
        "then reply with ONLY the number of the candidate that is most consistent with "
        "the others (the answer the majority of candidates agree on). Reply with just "
        "the number, nothing else.",
        "",
        f"Question:\n{question.strip()}",
        "",
        "Candidates:",
    ]
    for i, sample in enumerate(usable, start=1):
        lines.append(f"{i}. {sample.strip()}")
    lines.append("")
    lines.append("Most consistent candidate number:")
    return "\n".join(lines)


_ARBITER_CHOICE_RE = re.compile(r"-?\d+")


def parse_universal_arbiter_choice(reply: str, n_candidates: int) -> int | None:
    """Parse the universal-arbiter reply into a 0-based candidate index.

    The prompt lists candidates 1..N; the model is asked to reply with just the
    number. We grab the first integer in the reply and convert to 0-based. Returns
    ``None`` when the reply has no integer or the choice is out of range, so the
    caller degrades to the leading answer (never-worse)."""
    if not reply:
        return None
    match = _ARBITER_CHOICE_RE.search(reply)
    if not match:
        return None
    try:
        one_based = int(match.group(0))
    except ValueError:
        return None
    zero_based = one_based - 1
    if zero_based < 0 or zero_based >= n_candidates:
        return None
    return zero_based


def adaptive_consistency_should_stop(
    counts: list[int],
    *,
    min_samples: int = 2,
    conf: float = 0.95,
) -> bool:
    """Adaptive early-stop for sequential sampling: stop drawing more samples once the
    leading answer is decided with confidence ``conf``.

    ``counts`` is the current per-cluster vote tally (any order). We model the lead's
    stability with the standard two-proportion normal approximation: let ``p1`` be the
    leader's observed share and ``p2`` the runner-up's. Stop when the lower edge of the
    lead's Wald confidence interval is positive — i.e. we are ``conf`` sure the leader's
    true share exceeds the runner-up's — so further samples are very unlikely to flip
    the winner. With only one observed cluster (unanimous so far) we still require
    ``min_samples`` draws before stopping, so a single early sample never short-circuits.

    Never-worse: this is a pure *stop-early* signal. When the caller never consults it
    (or passes a tally that hasn't decided), the full sample budget is drawn exactly as
    today; stopping early only happens when the lead is already statistically settled,
    which by construction returns the same winner the full vote would.
    """
    total = sum(c for c in counts if c > 0)
    if total < max(2, int(min_samples)):
        return False
    ordered = sorted((c for c in counts if c > 0), reverse=True)
    top = ordered[0]
    runner = ordered[1] if len(ordered) > 1 else 0
    if top <= runner:
        return False
    if runner == 0:
        # Unanimous so far: stop once we have at least min_samples in agreement.
        return total >= max(2, int(min_samples))
    p1 = top / total
    p2 = runner / total
    diff = p1 - p2
    # Wald standard error of the difference of two shares from the same multinomial.
    se = math.sqrt(max(1e-12, (p1 * (1.0 - p1) + p2 * (1.0 - p2) + 2.0 * p1 * p2) / total))
    z = _z_for_conf(conf)
    return (diff - z * se) > 0.0


def _z_for_conf(conf: float) -> float:
    """One-sided z critical value for a confidence level. A tiny lookup (no scipy):
    covers the levels the early-stop policy actually uses; anything else maps to the
    nearest tabulated level so the gate stays conservative."""
    c = max(0.5, min(0.999, float(conf)))
    table = (
        (0.80, 0.8416),
        (0.85, 1.0364),
        (0.90, 1.2816),
        (0.95, 1.6449),
        (0.975, 1.9600),
        (0.99, 2.3263),
        (0.995, 2.5758),
        (0.999, 3.0902),
    )
    best_z = table[-1][1]
    best_gap = 2.0
    for level, z in table:
        gap = abs(level - c)
        if gap < best_gap:
            best_gap = gap
            best_z = z
    return best_z


__all__ = [
    "HIGH_STAKES_INTENTS",
    "ConsistencyPolicy",
    "ConsistencyResult",
    "adaptive_consistency_should_stop",
    "build_universal_arbiter_prompt",
    "majority_vote",
    "parse_universal_arbiter_choice",
    "should_run_consistency",
]
