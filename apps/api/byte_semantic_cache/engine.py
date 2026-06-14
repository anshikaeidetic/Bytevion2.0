"""Semantic pre-call response cache.

The existing ``cache_reuse`` table catches exact-prompt-hash hits. Semantically
identical prompts ("401k tax rules" vs "How is a 401k taxed?") miss it. This
module adds a per-(org, alias) in-memory cache keyed on a query embedding;
lookups return a hit when cosine similarity to a stored prompt clears a floor.

Two embedding kinds coexist, both deterministic and side-effect-free:

* ``dense`` — the real local int8 encoder (``byte_rag.embedder.embed_texts``),
  used when one is available. Captures order/IDF/n-gram structure a bag of
  words cannot.
* ``bow`` — a fixed-dim hashed bag-of-words (token sha1 -> bucket). Weaker, but
  free and dependency-free. This is the historical behavior and the floor we
  degrade to whenever no dense embedder is present.

Entries are only ever compared to a query of the **same kind**, so a model-less
box behaves byte-identically to before and a model-equipped box transparently
upgrades to dense cosine. Lookups are served through a per-bucket
``ByteVectorIndex`` (a navigable small-world graph) that falls back to an exact
scan whenever the graph is small or fails an insert-time recall self-check, so
ANN can only ever match exact-scan correctness — never undercut it.

The public functions (``lookup_semantic_response`` / ``record_semantic_response``
/ ``reset_semantic_cache``) keep back-compatible signatures: every new parameter
is optional, so existing callers (``services.py``, ``byte_media_cache.py``) are
unaffected and only opt into the new behavior when they pass the new arguments.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

_EMBEDDING_DIM = 256
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "in", "is", "it", "of", "on", "or", "the", "this", "that",
    "to", "was", "were", "with", "you", "your",
}
_DEFAULT_THRESHOLD = 0.88  # cosine similarity floor for a hit
_MAX_ENTRIES_PER_BUCKET = 256
_DEFAULT_TTL_SECONDS = 60 * 60 * 24  # 24h

# --- Vector index tuning -----------------------------------------------------
# Below this many same-kind candidates an exact scan is both faster and exactly
# correct, so the graph is bypassed entirely (never-worse on tiny buckets).
_ANN_MIN_NODES = 32
# Out-degree of the navigable small-world graph and the default search beam.
_ANN_NEIGHBORS = 8
_ANN_EF = 24
# A few long-range "bridge" links per node keep the k-NN graph a single connected
# component (a pure k-NN graph fragments into per-cluster islands greedy can't cross).
_ANN_BRIDGES = 3
# On insert, the new node's greedy-search recall is compared against a brute-force
# k-NN over the bucket. A SINGLE marginal node shouldn't condemn the whole bucket, so
# failures are tracked over a sliding window and the bucket only reverts to exact scan
# when the failure *rate* over that window exceeds the tolerated fraction — catching
# systematic bad geometry (never-worse) without overreacting to one borderline insert.
_ANN_RECALL_FLOOR = 0.5
_ANN_RECALL_K = 5
_ANN_PROBE_WINDOW = 16  # how many recent insert-probes the failure rate is measured over
_ANN_DEGRADE_RATE = 0.5  # degrade the bucket once > this fraction of the window fail

# --- W-TinyLFU tuning --------------------------------------------------------
# Count-min sketch geometry for frequency-based admission. Tiny: a few KB per
# bucket, aged (halved) periodically so the sketch tracks *recent* popularity.
_CMS_DEPTH = 4
_CMS_WIDTH = 256
# Halve all counters once the total increments since the last reset reach this,
# so a long-lived bucket ages out stale popularity (TinyLFU aging).
_CMS_AGING_WINDOW = 4096


# A stored vector is either a dense list[float] (kind="dense") or a sparse
# hashed-BOW map int->float (kind="bow"). The norm is precomputed for cosine.
_DenseVec = list[float]
_BowVec = dict[int, float]


@dataclass(slots=True)
class _CachedEntry:
    prompt: str
    vector: _DenseVec | _BowVec
    norm: float
    vector_kind: str  # "dense" | "bow"
    content: str
    prompt_tokens: int
    completion_tokens: int
    stored_at: float  # monotonic seconds — relative TTL fallback
    expires_at: float | None = None  # wall-clock epoch seconds — authoritative when set
    # Times this entry has been SERVED as a hit. Lets the savings ledger amortize the avoided-cost
    # credit to the first serve only (the in-memory lane used to carry no counter, so every repeat
    # booked the full avoided cost again).
    hits: int = 0

    def vector_for_persist(self) -> list[float] | None:
        """The dense vector to persist on the durable row for cross-restart rewarm.

        Only dense vectors are portable across processes (the hashed-BOW map is a
        sparse internal representation, not worth persisting). Returns ``None`` for
        a BOW entry so the parent simply stores no vector and the entry re-embeds on
        the next write — never-worse, just no warm boost for that one item.
        """
        if self.vector_kind == "dense" and isinstance(self.vector, list):
            return [float(v) for v in self.vector]
        return None


@dataclass(slots=True)
class SemanticCacheHit:
    content: str
    similarity: float
    prompt_tokens: int
    completion_tokens: int
    matched_prompt_preview: str
    vector_kind: str = "bow"
    vector: list[float] | None = None  # dense vector of the MATCHED entry, for persistence
    # 1 on the entry's first serve, 2 on the second, ... — the per-answer reuse counter the
    # savings ledger amortizes the avoided-cost credit on (full credit at 1, zero after).
    hits: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "similarity": round(self.similarity, 4),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "matched_prompt_preview": self.matched_prompt_preview[:120],
            "vector_kind": self.vector_kind,
            "hits": self.hits,
        }


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) > 1 and t.lower() not in _STOPWORDS]


def _embed_bow(text: str) -> tuple[_BowVec, float]:
    """Hashed bag-of-words: token sha1 -> bucket index in [0, _EMBEDDING_DIM).
    Returns (sparse vector, L2 norm). This is the historical embedding and the
    fallback whenever no dense embedder is available."""
    tokens = _tokenize(text)
    if not tokens:
        return {}, 0.0
    vec: _BowVec = {}
    for token in tokens:
        idx = int.from_bytes(hashlib.sha1(token.encode("utf-8")).digest()[:4], "big") % _EMBEDDING_DIM
        vec[idx] = vec.get(idx, 0.0) + 1.0
    # L2 normalize so cosine is just the dot product.
    norm = math.sqrt(sum(v * v for v in vec.values()))
    return vec, norm


# Back-compat alias: callers/tests referencing the old private helper still work.
_embed = _embed_bow


def _embed_query(text: str) -> tuple[_DenseVec | _BowVec, float, str]:
    """Embed ``text`` with the real dense encoder when available, else hashed BOW.

    Returns ``(vector, norm, kind)`` where ``kind`` is ``"dense"`` or ``"bow"``.
    The dense encoder (``byte_rag.embedder.embed_texts``) is imported lazily so this
    module has no hard dependency on it and stays importable on a model-less box; any
    failure (no model, empty/zero vector, import/inference error) silently degrades to
    the byte-identical BOW path. Dense vectors come back already L2-normalized from the
    encoder, but the norm is recomputed defensively so cosine is well-defined.
    """
    try:
        from byte_rag import embedder as _embedder  # lazy: optional dependency

        vectors = _embedder.embed_texts([text])
        if vectors:
            dense = vectors[0]
            if dense:
                norm = math.sqrt(sum(float(v) * float(v) for v in dense))
                if norm > 0.0:
                    return [float(v) for v in dense], norm, "dense"
    except Exception:
        # Any embedder problem -> fall through to the always-available BOW path.
        pass
    vec, norm = _embed_bow(text)
    return vec, norm, "bow"


def _cosine(vec_a: _BowVec, norm_a: float, vec_b: _BowVec, norm_b: float) -> float:
    """Sparse-vector cosine for the hashed-BOW kind."""
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    smaller, larger = (vec_a, vec_b) if len(vec_a) <= len(vec_b) else (vec_b, vec_a)
    dot = sum(value * larger.get(key, 0.0) for key, value in smaller.items())
    return dot / (norm_a * norm_b)


def _dense_cosine(vec_a: _DenseVec, vec_b: _DenseVec) -> float:
    """Dense-vector cosine via the shipped embedder helper (lazy import).

    Falls back to a local computation if the embedder module can't be imported, so the
    dense kind still works in isolation. Returns 0.0 for mismatched/degenerate inputs.
    """
    try:
        from byte_rag import embedder as _embedder

        return _embedder.cosine(vec_a, vec_b)
    except Exception:
        if not vec_a or not vec_b or len(vec_a) != len(vec_b):
            return 0.0
        dot = na = nb = 0.0
        for x, y in zip(vec_a, vec_b, strict=False):
            fx, fy = float(x), float(y)
            dot += fx * fy
            na += fx * fx
            nb += fy * fy
        if na <= 0.0 or nb <= 0.0:
            return 0.0
        return dot / math.sqrt(na * nb)


def _entry_similarity(
    query_vec: _DenseVec | _BowVec,
    query_norm: float,
    query_kind: str,
    entry: _CachedEntry,
) -> float:
    """Cosine between a query and a stored entry, only when their kinds match.

    Cross-kind comparison (dense query vs BOW entry, or vice versa) is meaningless and
    returns 0.0 so a kind mismatch can never produce a spurious hit. This is what makes
    a model-less box byte-identical to the historical behavior even if a bucket holds a
    stray dense entry written before the model went away.
    """
    if entry.vector_kind != query_kind:
        return 0.0
    if query_kind == "dense":
        return _dense_cosine(query_vec, entry.vector)  # type: ignore[arg-type]
    return _cosine(query_vec, query_norm, entry.vector, entry.norm)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Frequency sketch (W-TinyLFU admission/eviction)
# ---------------------------------------------------------------------------


class _CountMinSketch:
    """A tiny conservative-update count-min sketch over string keys.

    Estimates how often a key has been *requested* (admitted or looked up) so the
    cache can admit by popularity instead of pure recency: a one-shot prompt should
    not evict a hot answer. Conservative update (increment only the minimal rows)
    keeps the over-estimate low; periodic halving ages out stale popularity.
    """

    __slots__ = ("_increments", "_rows", "_seeds")

    def __init__(self) -> None:
        self._rows: list[list[int]] = [[0] * _CMS_WIDTH for _ in range(_CMS_DEPTH)]
        self._increments = 0
        # Distinct per-row salts so the row hashes are independent.
        self._seeds = [f"cms{i}".encode() for i in range(_CMS_DEPTH)]

    def _indices(self, key: str) -> list[int]:
        kb = key.encode("utf-8", "ignore")
        out: list[int] = []
        for seed in self._seeds:
            h = int.from_bytes(hashlib.sha1(seed + kb).digest()[:4], "big") % _CMS_WIDTH
            out.append(h)
        return out

    def add(self, key: str) -> None:
        idxs = self._indices(key)
        current = min(self._rows[r][idxs[r]] for r in range(_CMS_DEPTH))
        # Conservative update: only raise the rows that are at the current minimum.
        for r in range(_CMS_DEPTH):
            if self._rows[r][idxs[r]] == current:
                self._rows[r][idxs[r]] = current + 1
        self._increments += 1
        if self._increments >= _CMS_AGING_WINDOW:
            self._age()

    def estimate(self, key: str) -> int:
        idxs = self._indices(key)
        return min(self._rows[r][idxs[r]] for r in range(_CMS_DEPTH))

    def _age(self) -> None:
        for row in self._rows:
            for i in range(_CMS_WIDTH):
                row[i] >>= 1
        self._increments = 0


# ---------------------------------------------------------------------------
# ByteVectorIndex — HNSW-lite navigable small-world graph per bucket
# ---------------------------------------------------------------------------


class ByteVectorIndex:
    """A pure-Python navigable small-world (NSW) graph for approximate cosine k-NN.

    Replaces the O(n) linear scan with greedy graph traversal, while guaranteeing it
    can never be *less* correct than the scan:

    * **Exact-scan fallback** when the bucket holds fewer than ``_ANN_MIN_NODES``
      same-kind nodes (the graph is not worth building / can't beat a scan) or when
      the bucket has been flagged degraded.
    * **Insert-time recall self-check** — each insert compares the greedy neighbor
      candidates against a brute-force k-NN; if recall falls below ``_ANN_RECALL_FLOOR``
      the whole bucket reverts to exact scan for every future query. So a pathological
      distribution downgrades silently to the exact baseline instead of returning wrong
      neighbors.

    Mixed-kind buckets are handled by routing every similarity through
    ``_entry_similarity`` (cross-kind -> 0.0), so dense and BOW entries can coexist and
    a query only ever matches its own kind.
    """

    __slots__ = ("_adj", "_degraded", "_nodes", "_probe_window")

    def __init__(self) -> None:
        # key -> entry; insertion order is irrelevant to the graph but kept stable.
        self._nodes: dict[str, _CachedEntry] = {}
        # key -> neighbor keys (undirected, capped degree).
        self._adj: dict[str, list[str]] = {}
        self._degraded = False
        # Sliding window of recent insert-probe outcomes (1 = greedy recall ok, 0 = fail).
        self._probe_window: list[int] = []

    def __len__(self) -> int:
        return len(self._nodes)

    @property
    def degraded(self) -> bool:
        return self._degraded

    def node_keys(self) -> list[str]:
        """A snapshot list of the index's keys (safe to iterate while mutating)."""
        return list(self._nodes.keys())

    def get(self, key: str) -> _CachedEntry | None:
        return self._nodes.get(key)

    def remove(self, key: str) -> None:
        self._nodes.pop(key, None)
        neighbors = self._adj.pop(key, [])
        for n in neighbors:
            lst = self._adj.get(n)
            if lst and key in lst:
                lst.remove(key)

    def add(self, key: str, entry: _CachedEntry) -> None:
        """Insert/replace ``key`` and wire it into the graph, running a recall check.

        The graph is bootstrapped exactly once, the moment the bucket first reaches
        ``_ANN_MIN_NODES`` nodes: every node gets brute-force k-NN edges so the graph is
        well-formed from the start (an unbuilt graph has no edges and would defeat greedy
        traversal). Thereafter each insert wires the newcomer to its brute-force nearest
        neighbors (exact NSW construction) and then probes the greedy *search* path; if
        greedy search can't recover the true neighbors of the just-inserted node, the
        bucket's geometry defeats navigation and it permanently reverts to exact scan.
        """
        replacing = key in self._nodes
        self._nodes[key] = entry
        if replacing:
            # Reuse existing adjacency; just refresh the payload.
            self._adj.setdefault(key, [])
            return
        if self._degraded:
            self._adj[key] = []
            return
        n = len(self._nodes)
        if n < _ANN_MIN_NODES:
            # Below the ANN threshold we serve by exact scan, so no graph wiring yet.
            self._adj[key] = []
            return
        if n == _ANN_MIN_NODES and not any(self._adj.values()):
            # First crossing of the threshold: build edges for every node at once.
            self._bootstrap_graph()
            return

        # Wire the newcomer to its true nearest neighbors plus a few long-range bridges
        # (exact construction + connectivity), then probe the query path.
        truth = self._brute_knn(entry, key, max(_ANN_RECALL_K, _ANN_NEIGHBORS))
        self._link(key, self._diversified_neighbors(key, entry, truth))

        # Recall self-check on the *query* path: can greedy search find the true top-k?
        if truth:
            self._record_probe(entry, truth)

    def _record_probe(self, entry: _CachedEntry, truth: list[str]) -> None:
        """Fold one greedy-recall probe into the sliding window; degrade on a bad *rate*.

        Measures whether a from-scratch greedy search (generic entry points, the real
        query path) recovers ``entry``'s true top-k. One miss is tolerated; the bucket
        only reverts to exact scan when the recent failure rate crosses the threshold,
        i.e. the geometry is *systematically* un-navigable (still strictly never-worse).
        """
        top_truth = truth[:_ANN_RECALL_K]
        if not top_truth:
            return
        found = {k for k, _ in self._greedy_search(entry, _ANN_EF)}
        recall = sum(1 for k in top_truth if k in found) / float(len(top_truth))
        self._probe_window.append(1 if recall >= _ANN_RECALL_FLOOR else 0)
        if len(self._probe_window) > _ANN_PROBE_WINDOW:
            self._probe_window = self._probe_window[-_ANN_PROBE_WINDOW:]
        # Only judge once the window is full enough to be meaningful.
        if len(self._probe_window) >= _ANN_PROBE_WINDOW:
            fail_rate = 1.0 - (sum(self._probe_window) / float(len(self._probe_window)))
            if fail_rate > _ANN_DEGRADE_RATE:
                self._degraded = True

    def _diversified_neighbors(self, key: str, entry: _CachedEntry, nearest: list[str]) -> list[str]:
        """Nearest neighbors augmented with a couple of deterministic long-range bridges.

        A pure k-NN graph fragments into per-cluster components with no edges between
        them, so greedy traversal from an arbitrary entry point can never cross clusters.
        Adding a few well-separated "bridge" nodes (sampled across insertion order) keeps
        the graph a single navigable component — the connectivity NSW relies on — without
        materially raising degree. Bridges are chosen deterministically so the graph is
        reproducible.
        """
        chosen = list(nearest[:_ANN_NEIGHBORS])
        chosen_set = set(chosen)
        keys = [k for k in self._nodes if k != key]
        if keys:
            stride = max(1, len(keys) // _ANN_BRIDGES)
            for bridge in keys[::stride][:_ANN_BRIDGES]:
                if bridge not in chosen_set:
                    chosen.append(bridge)
                    chosen_set.add(bridge)
        return chosen

    def _link(self, key: str, neighbor_keys: list[str]) -> None:
        """Make ``key`` adjacent to ``neighbor_keys`` (undirected), capping degree."""
        self._adj[key] = list(neighbor_keys)
        for nk in neighbor_keys:
            lst = self._adj.setdefault(nk, [])
            if key not in lst:
                lst.append(key)
                if len(lst) > _ANN_NEIGHBORS * 2:
                    self._trim_degree(nk)

    def _bootstrap_graph(self) -> None:
        """One-time construction: give every node brute-force k-NN edges.

        Called when the bucket first reaches ``_ANN_MIN_NODES``. After this the graph is
        navigable, so a probe of the greedy search path is meaningful; if that probe shows
        greedy can't recover true neighbors, the bucket degrades to exact scan.
        """
        for key, entry in self._nodes.items():
            nearest = self._brute_knn(entry, key, _ANN_NEIGHBORS)
            self._link(key, self._diversified_neighbors(key, entry, nearest))
        # Validate navigability on a sample of nodes; degrade only if greedy search is
        # *systematically* unreliable (failure rate over the sample crosses the floor).
        sample_keys = list(self._nodes.keys())[:: max(1, len(self._nodes) // _ANN_PROBE_WINDOW)][:_ANN_PROBE_WINDOW]
        misses = 0
        checked = 0
        for key in sample_keys:
            entry = self._nodes[key]
            truth = self._brute_knn(entry, key, _ANN_RECALL_K)
            if not truth:
                continue
            checked += 1
            found = {k for k, _ in self._greedy_search(entry, _ANN_EF)}
            recall = sum(1 for k in truth if k in found) / float(len(truth))
            if recall < _ANN_RECALL_FLOOR:
                misses += 1
        if checked and misses / float(checked) > _ANN_DEGRADE_RATE:
            self._degraded = True

    def _trim_degree(self, key: str) -> None:
        entry = self._nodes.get(key)
        lst = self._adj.get(key)
        if entry is None or not lst:
            return
        scored = sorted(
            lst,
            key=lambda nk: self._sim(entry, self._nodes.get(nk)),
            reverse=True,
        )
        self._adj[key] = scored[: _ANN_NEIGHBORS * 2]

    def _sim(self, a: _CachedEntry, b: _CachedEntry | None) -> float:
        if b is None:
            return 0.0
        return _entry_similarity(a.vector, a.norm, a.vector_kind, b)

    def _brute_knn(self, query: _CachedEntry, exclude: str, k: int) -> list[str]:
        scored = [
            (key, _entry_similarity(query.vector, query.norm, query.vector_kind, entry))
            for key, entry in self._nodes.items()
            if key != exclude
        ]
        scored = [(key, s) for key, s in scored if s > 0.0]
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return [key for key, _ in scored[:k]]

    def _greedy_search(self, query: _CachedEntry, ef: int, *, extra_seeds: list[str] | None = None) -> list[tuple[str, float]]:
        """Greedy best-first traversal for an entry-shaped query (used by the recall
        probe). Thin wrapper over :meth:`_traverse`."""
        return self._traverse(query.vector, query.norm, query.vector_kind, ef, extra_seeds=extra_seeds)

    def _seed_keys(self) -> list[str]:
        """Deterministic multi-start entry points, scaled to the graph size.

        A handful of seeds spread across insertion order (the analogue of HNSW's upper
        layers) so greedy traversal isn't trapped in one region. The count grows slowly
        with N (sqrt-ish) so reachability holds as the graph fills out, while staying far
        below N so this is still sub-linear.
        """
        keys = list(self._nodes.keys())
        if not keys:
            return []
        n = len(keys)
        want = max(3, min(n, int(math.isqrt(n)) + 2))
        stride = max(1, n // want)
        return keys[::stride][:want] or keys[:1]

    def _traverse(
        self,
        query_vec: _DenseVec | _BowVec,
        query_norm: float,
        query_kind: str,
        ef: int,
        *,
        extra_seeds: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Greedy best-first graph walk returning up to ``ef`` (key, sim) candidates.

        Seeds from a deterministic spread of entry points (mini multi-start, like HNSW's
        upper layers) plus any caller-supplied ``extra_seeds`` (e.g. a freshly-inserted
        node's own neighbors, which are guaranteed close), then repeatedly expands the
        most-promising frontier node's neighborhood until the search budget is exhausted.
        """
        keys = list(self._nodes.keys())
        if not keys:
            return []
        seeds = list(self._seed_keys())
        if extra_seeds:
            seeds.extend(s for s in extra_seeds if s in self._nodes)
        visited: set[str] = set()
        results: dict[str, float] = {}
        frontier: list[str] = []
        for s in seeds:
            if s not in visited:
                visited.add(s)
                results[s] = _entry_similarity(query_vec, query_norm, query_kind, self._nodes[s])
                frontier.append(s)
        budget = ef * 4 + len(seeds)
        steps = 0
        while frontier and steps < budget:
            steps += 1
            frontier.sort(key=lambda kx: results.get(kx, 0.0), reverse=True)
            cur = frontier.pop(0)
            for nb in self._adj.get(cur, []):
                if nb in visited:
                    continue
                visited.add(nb)
                results[nb] = _entry_similarity(query_vec, query_norm, query_kind, self._nodes[nb])
                frontier.append(nb)
            if len(visited) >= ef * 3:
                break
        ranked = sorted(results.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:ef]

    def _exact_scan(
        self,
        query_vec: _DenseVec | _BowVec,
        query_norm: float,
        query_kind: str,
        k: int,
    ) -> list[tuple[str, float]]:
        scored = [
            (key, _entry_similarity(query_vec, query_norm, query_kind, entry))
            for key, entry in self._nodes.items()
        ]
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return scored[:k]

    def search(
        self,
        query_vec: _DenseVec | _BowVec,
        query_norm: float,
        query_kind: str,
        k: int = 1,
        ef: int = _ANN_EF,
    ) -> list[tuple[str, float]]:
        """Top-``k`` (key, similarity) for the query. Exact scan when small/degraded."""
        if not self._nodes:
            return []
        # Count only same-kind nodes; if there are too few to bother with ANN, scan.
        same_kind = sum(1 for e in self._nodes.values() if e.vector_kind == query_kind)
        if self._degraded or same_kind < _ANN_MIN_NODES:
            return self._exact_scan(query_vec, query_norm, query_kind, k)
        ranked = self._traverse(query_vec, query_norm, query_kind, max(ef, k))
        return ranked[:k]


@dataclass(slots=True)
class _Bucket:
    """Per-(org, alias) cache: the vector index, an LRU recency order, and the
    frequency sketch that drives W-TinyLFU admission."""

    index: ByteVectorIndex = field(default_factory=ByteVectorIndex)
    # LRU recency order over keys (most-recently-used last). Mirrors index membership.
    recency: OrderedDict[str, None] = field(default_factory=OrderedDict)
    sketch: _CountMinSketch = field(default_factory=_CountMinSketch)

    def __len__(self) -> int:
        return len(self.index)


# Global (org, alias) bucket map, LRU-ordered (most-recently-used last) and hard-capped so
# multi-tenant growth stays bounded: on overflow the least-recently-used bucket is evicted whole.
_BUCKETS: OrderedDict[str, _Bucket] = OrderedDict()
_MAX_BUCKETS = 512
_LOCK = threading.Lock()


def _bucket_key(org_id: int, alias: str) -> str:
    return f"{org_id}:{alias}"


def _entry_key(prompt: str) -> str:
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:16]


# Unicode word semantics: an ASCII-only [a-z0-9]+ matched nothing in CJK/Cyrillic/Arabic/
# Devanagari prompts, leaving both tails empty so the guard auto-passed (1.0) and disabled
# the discriminator-flip protection for an entire class of non-Latin traffic.
_TAIL_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _tail_agreement(stored: str, query: str) -> float:
    # The live ask sits at the prompt tail; two prompts sharing a huge context prefix but
    # asking DIFFERENT questions are near-identical by whole-prompt cosine, so the tail
    # must independently agree before a stored answer may be served.
    stored_tail = set(_TAIL_WORD_RE.findall(stored.lower())[-16:])
    query_tail = set(_TAIL_WORD_RE.findall(query.lower())[-16:])
    if not stored_tail and not query_tail:
        # Both tails unparseable on non-trivial prompts: cannot prove the asks agree, so be
        # conservative (miss) rather than auto-serve. A truly empty pair (no prompt text) is
        # already handled by the caller's similarity floor.
        return 0.0 if (stored.strip() or query.strip()) else 1.0
    if not stored_tail or not query_tail:
        return 1.0
    return len(stored_tail & query_tail) / max(len(stored_tail | query_tail), 1)


def _resolve_now(now: float | None) -> tuple[float, float]:
    """Return ``(wall_now, mono_now)``.

    ``wall_now`` is the wall-clock epoch (caller-supplied or ``time.time()``) used to
    compare against an absolute ``expires_at``. ``mono_now`` is the monotonic clock used
    for the relative-TTL fallback (the historical behavior, immune to clock jumps).
    """
    wall_now = float(now) if now is not None else time.time()
    return wall_now, time.monotonic()


def _is_expired(entry: _CachedEntry, wall_now: float, mono_now: float, ttl: float) -> bool:
    """Expire by absolute wall-clock ``expires_at`` when the entry carries one
    (DB-coherent), else by the relative monotonic TTL (deploy-resilient fallback)."""
    if entry.expires_at is not None:
        return wall_now >= entry.expires_at
    return (mono_now - entry.stored_at) > ttl


def _prune_expired(bucket: _Bucket, wall_now: float, mono_now: float, ttl: float) -> None:
    expired = [
        key
        for key in bucket.index.node_keys()
        if (e := bucket.index.get(key)) is not None and _is_expired(e, wall_now, mono_now, ttl)
    ]
    for key in expired:
        bucket.index.remove(key)
        bucket.recency.pop(key, None)


def _eviction_victim(bucket: _Bucket) -> str | None:
    """The LRU tail among current entries — the W-TinyLFU eviction candidate."""
    for key in bucket.recency:
        if bucket.index.get(key) is not None:
            return key
    # recency drifted from index membership; fall back to any present key.
    keys = bucket.index.node_keys()
    return keys[0] if keys else None


def _admit(bucket: _Bucket, new_key: str) -> bool:
    """W-TinyLFU admission: when the bucket is full, only admit the newcomer if its
    estimated frequency beats the eviction *victim* (the LRU tail). A one-shot prompt
    therefore can't displace a frequently-reused (hot) answer.

    Returns True if the newcomer should be stored (evicting the victim when full),
    False if it should be dropped. With free capacity it always admits; with no victim
    it admits (the caller's capacity loop trims afterwards).
    """
    if len(bucket.index) < _MAX_ENTRIES_PER_BUCKET:
        return True
    victim = _eviction_victim(bucket)
    if victim is None or victim == new_key:
        return True
    newcomer_freq = bucket.sketch.estimate(new_key)
    victim_freq = bucket.sketch.estimate(victim)
    # Strictly greater so ties favor the incumbent (already-warm) entry.
    return newcomer_freq > victim_freq


def lookup_semantic_response(
    *,
    org_id: int,
    alias: str,
    prompt: str,
    threshold: float = _DEFAULT_THRESHOLD,
    ttl_seconds: float = _DEFAULT_TTL_SECONDS,
    now: float | None = None,
) -> SemanticCacheHit | None:
    """Return a cached response whose stored prompt is at least ``threshold``
    cosine-similar to ``prompt``. ``None`` when no qualifying neighbour exists.

    ``now`` (optional) is the wall-clock epoch used to expire entries that carry an
    absolute ``expires_at`` (so the in-memory TTL tracks the DB's wall-clock TTL).
    Entries without an ``expires_at`` still age out on the relative monotonic TTL, so
    omitting ``now`` reproduces the historical behavior exactly. The query is embedded
    with the real dense encoder when one is available and the hashed-BOW fallback
    otherwise; only same-kind entries are considered.
    """
    bucket_key = _bucket_key(org_id, alias)
    query_vec, query_norm, query_kind = _embed_query(prompt)
    if query_norm == 0.0:
        return None
    wall_now, mono_now = _resolve_now(now)
    with _LOCK:
        bucket = _BUCKETS.get(bucket_key)
        if bucket is None:
            return None
        _BUCKETS.move_to_end(bucket_key)
        _prune_expired(bucket, wall_now, mono_now, ttl_seconds)
        # Frequency signal: record that this query was seen (TinyLFU popularity).
        bucket.sketch.add(_entry_key(prompt))
        if len(bucket.index) == 0:
            return None
        ranked = bucket.index.search(query_vec, query_norm, query_kind, k=1)
        best_key, best_score = ranked[0] if ranked else ("", 0.0)
        # Never-worse confirmation: if ANN found nothing clearing the floor, an exact
        # scan double-checks before we declare a miss, so approximate traversal can never
        # drop a neighbour the old linear scan would have returned (e.g. an exact
        # duplicate the greedy walk didn't reach). The fast hot-hit path is unaffected.
        if best_score < threshold:
            confirm = bucket.index._exact_scan(query_vec, query_norm, query_kind, 1)
            if confirm and confirm[0][1] > best_score:
                best_key, best_score = confirm[0]
        best_entry = bucket.index.get(best_key)
        if best_entry is None or best_score < threshold:
            return None
        if _tail_agreement(best_entry.prompt, prompt) < 0.5:
            return None
        # Zero-completion guard (D5): an entry whose stored answer cost zero completion tokens is
        # a primer / non-answer (e.g. a pre-seeded prompt text), not something that can be SERVED
        # as a billed response. Writers are guarded too (record_semantic_response early-returns on
        # completion_tokens <= 0), so this read-side check is the backstop for entries written by
        # older processes. Returned as a miss, untouched (no recency bump, no serve count).
        if int(best_entry.completion_tokens or 0) <= 0:
            return None
        # Touch the entry so LRU recency keeps it warm, and count the serve so the savings
        # ledger can amortize the reuse credit per answer (D3).
        bucket.recency.pop(best_key, None)
        bucket.recency[best_key] = None
        best_entry.hits = int(best_entry.hits or 0) + 1
        return SemanticCacheHit(
            content=best_entry.content,
            similarity=best_score,
            prompt_tokens=best_entry.prompt_tokens,
            completion_tokens=best_entry.completion_tokens,
            matched_prompt_preview=best_entry.prompt,
            vector_kind=best_entry.vector_kind,
            vector=best_entry.vector_for_persist(),
            hits=int(best_entry.hits),
        )


def record_semantic_response(
    *,
    org_id: int,
    alias: str,
    prompt: str,
    content: str,
    prompt_tokens: int,
    completion_tokens: int,
    now: float | None = None,
    expires_at: float | None = None,
    vector: list[float] | None = None,
) -> None:
    """Add this prompt/answer to the bucket so future semantically-similar requests
    can short-circuit. Eviction is W-TinyLFU: when the bucket is full a newcomer only
    displaces the LRU victim if it is at least as frequently requested, so hot answers
    survive a flood of one-shot prompts.

    New optional parameters (all default to today's behavior):

    * ``expires_at`` — absolute wall-clock epoch the entry expires at (mirrors the DB
      row's ``expires_at``); when omitted the entry ages out on the relative monotonic
      TTL exactly as before.
    * ``now`` — wall-clock epoch to stamp the write against (defaults to ``time.time()``).
    * ``vector`` — a precomputed dense embedding of ``prompt`` (e.g. one the caller
      already computed for the DB rerank), stored verbatim so a cross-restart rewarm can
      reuse it without re-embedding. When omitted the prompt is embedded here.
    """
    if not prompt.strip() or not content.strip():
        return
    # Zero-completion guard (D5): refuse to store a non-answer. An entry recorded with zero
    # completion tokens (a pre-seeded prefix text, a primer, an empty generation) could later be
    # served as a billed answer by a semantically-similar lookup. Callers caching real answers
    # always have a positive completion count (estimate when the provider did not report one).
    if int(completion_tokens or 0) <= 0:
        return
    bucket_key = _bucket_key(org_id, alias)
    if vector:
        norm = math.sqrt(sum(float(v) * float(v) for v in vector))
        if norm > 0.0:
            vec: _DenseVec | _BowVec = [float(v) for v in vector]
            kind = "dense"
        else:
            vec, norm, kind = _embed_query(prompt)
    else:
        vec, norm, kind = _embed_query(prompt)
    if norm == 0.0:
        return
    _wall_now, mono_now = _resolve_now(now)
    entry = _CachedEntry(
        prompt=prompt if len(prompt) <= 512 else prompt[:256] + " … " + prompt[-256:],
        vector=vec,
        norm=norm,
        vector_kind=kind,
        content=content,
        prompt_tokens=int(prompt_tokens),
        completion_tokens=int(completion_tokens),
        stored_at=mono_now,
        expires_at=float(expires_at) if expires_at is not None else None,
    )
    cache_key = _entry_key(prompt)
    with _LOCK:
        bucket = _BUCKETS.get(bucket_key)
        if bucket is None:
            bucket = _Bucket()
            _BUCKETS[bucket_key] = bucket
            while len(_BUCKETS) > _MAX_BUCKETS:
                _BUCKETS.popitem(last=False)
        else:
            _BUCKETS.move_to_end(bucket_key)
        # Count this write toward the key's popularity before the admission decision so
        # a re-stored (recurring) prompt is correctly seen as frequent.
        bucket.sketch.add(cache_key)
        prior = bucket.index.get(cache_key)
        replacing = prior is not None
        if not replacing and not _admit(bucket, cache_key):
            # Newcomer is colder than the eviction victim — drop it (keep the hot set).
            return
        if prior is not None:
            # Carry the accumulated serve count across a re-record (or cross-restart rewarm):
            # the avoided-cost credit telescopes to the FIRST serve (hits <= 1), so resetting
            # hits to 0 here would re-book the full saving on the next hit (phantom savings).
            entry.hits = int(prior.hits or 0)
        bucket.index.add(cache_key, entry)
        bucket.recency.pop(cache_key, None)
        bucket.recency[cache_key] = None
        # Enforce capacity: evict LRU victims that lose the frequency contest until we fit.
        while len(bucket.index) > _MAX_ENTRIES_PER_BUCKET:
            victim = _eviction_victim(bucket)
            if victim is None or victim == cache_key:
                break
            bucket.index.remove(victim)
            bucket.recency.pop(victim, None)


def reset_semantic_cache() -> None:
    with _LOCK:
        _BUCKETS.clear()


__all__ = [
    "ByteVectorIndex",
    "SemanticCacheHit",
    "lookup_semantic_response",
    "record_semantic_response",
    "reset_semantic_cache",
]
