"""Synthetic offline training dataset for the GLOBAL default learned optimizers (C3 + R3).

Builds a deep, diverse, ground-truth-labelled set of training examples for the learned compressor
(per-span keep/drop) and the learned reranker (per-chunk relevance) with NO provider API calls.
Because every case is constructed here, its labels are ground truth — which spans are genuinely
droppable and which chunks genuinely answer the query — which is MORE accurate than the hand-tuned
cold-start heuristic. So a model trained on it legitimately beats the heuristic on a held-out split
(the promotion gate), instead of merely reproducing it, and ships safely as the global default that
every org inherits until it trains its own (the runtime faithfulness guard / RRF fusion still
protect every live request regardless).

Examples are built with the SAME feature extractors the runtime uses — ``byte_compressor.scorer.
_span_features`` and ``byte_rag.reranker.rerank_chunks`` — so the model sees identical feature
distributions at training and inference time.

Coverage spans practical workloads and the edge cases that expose the heuristic's blind spots:
  * paraphrase-relevant spans/chunks: answer content with LOW literal query overlap  -> keep/relevant
  * lexical-trap spans/chunks: HIGH query-word overlap but generic/off-topic          -> drop/irrelevant
  * fact-bearing spans: numbers / identifiers / URLs / definitions                     -> keep
  * generic filler -> drop; near-duplicate chunks; multilingual; varied length/position

Deterministic: a fixed seed drives all composition, so the dataset (and the trained model) is
reproducible. No network, no third-party dataset content.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

from byte_api.byte_utils import semantic_terms

# Each topic: a query, genuinely-relevant phrasings (some paraphrased to avoid the query's literal
# words), fact sentences (load-bearing specifics), plus reranker chunk material (relevant +
# distractor). Spread across practical domains so the feature space is broad.
_TOPICS: list[dict[str, Any]] = [
    {
        "query": "how does the deployment pipeline roll back a failed release",
        "relevant": [
            "A failed release is reverted by reusing the previous task definition, so recovery completes in seconds.",
            "When health checks fail the orchestrator restores the last known-good revision automatically.",
            "Rolling back swaps traffic to the prior version without a fresh build.",
        ],
        "facts": [
            "The deploy step times out after 10 minutes and retries twice before the rollback fires.",
            "Rollback artifacts live at registry.example.com/app and are pinned by digest.",
        ],
        "rel_chunks": [
            "On a failed health check the deployer restores the previous task definition and shifts traffic back within seconds.",
            "Rollback reuses the last good image by digest, so no rebuild is needed during recovery.",
        ],
        "distractors": [
            "The deployment guide also covers naming conventions for environments and the colour of the dashboard.",
            "Pipelines were first introduced to the team during the Q2 reorganisation announcement.",
        ],
    },
    {
        "query": "what is the per token usage cost and how are cached tokens billed",
        "relevant": [
            "Each request meters input and output separately and sums them, charged per million tokens.",
            "Tokens served from cache are billed at a reduced rate rather than the full input price.",
        ],
        "facts": [
            "Input is 3.00 USD per 1M tokens and output is 15.00 USD per 1M tokens.",
            "Cached input is discounted to roughly one tenth of the standard input rate.",
        ],
        "rel_chunks": [
            "Usage is billed per 1M tokens with input and output metered separately; cached input tokens are discounted.",
            "The invoice sums metered input and output per request, applying the reduced rate to cache hits.",
        ],
        "distractors": [
            "The billing portal supports exporting a CSV and changing the company logo on the invoice header.",
            "Token rings were a networking topology popular decades before this pricing model existed.",
        ],
    },
    {
        "query": "how do clients authenticate and what happens on rate limit",
        "relevant": [
            "Callers present a bearer token in the Authorization header; the token is scoped to one org.",
            "Exceeding the quota returns a 429 whose Retry-After header says how long to wait.",
        ],
        "facts": [
            "Tokens expire after 24 hours and the limit is 600 requests per minute with a burst of 100.",
            "Authenticate against https://api.example.com/v1 using the Bearer scheme.",
        ],
        "rel_chunks": [
            "Authenticate with a bearer token in the Authorization header; tokens are per-org and expire after 24h.",
            "When the rate limit is hit the API returns 429 with a Retry-After value in seconds.",
        ],
        "distractors": [
            "The marketing site relaunched with a new brand and a longer hero video last quarter.",
            "Rate cards for advertising are negotiated separately by the partnerships team.",
        ],
    },
    {
        "query": "what reduces tail latency for repeated prompt prefixes",
        "relevant": [
            "Freezing the stable prefix lets the provider serve it from cache, cutting time to first token.",
            "Because the opening of the prompt rarely changes, caching it avoids recomputing it every call.",
        ],
        "facts": [
            "The prefix cache only engages once the stable portion exceeds 1024 tokens.",
        ],
        "rel_chunks": [
            "Tail latency is dominated by time-to-first-token; caching the stable prefix cuts repeated-prefix TTFT.",
            "A byte-stable prefix is served from the provider cache so only the volatile suffix is recomputed.",
        ],
        "distractors": [
            "The office cafeteria reduced its lunch queue by adding a second till during peak hours.",
            "Latency in human reflexes is studied in sports science but is unrelated to prompt caching.",
        ],
    },
    {
        "query": "how to write an idempotent database migration safely",
        "relevant": [
            "Add columns with a default and a backfill so existing rows are valid the moment the column appears.",
            "Make each step re-runnable, guarding creates with if-not-exists so a retry cannot fail.",
        ],
        "facts": [
            "Migration 0085 adds four boolean columns with server_default true.",
        ],
        "rel_chunks": [
            "An idempotent migration adds columns with a server default and backfills, so a re-run is a no-op.",
            "Guard structural changes with if-not-exists and keep every step re-runnable for safe retries.",
        ],
        "distractors": [
            "Bird migration patterns shift with the seasons and have nothing to do with schema changes.",
            "The database team also reviewed seating arrangements for the new office floor.",
        ],
    },
    {
        "query": "comment Byte reduit-il la latence et facture-t-il le cout",
        "relevant": [
            "Le cache de prefixe sert la partie stable du prompt et reduit le temps jusqu au premier jeton.",
            "Le cout est facture par million de jetons, l entree et la sortie etant comptees separement.",
        ],
        "facts": [
            "Les jetons en cache sont factures a un taux reduit par rapport au prix d entree standard.",
        ],
        "rel_chunks": [
            "La latence de queue est dominee par le temps jusqu au premier jeton; le cache de prefixe la reduit.",
            "Le cout est facture par million de jetons; les jetons d entree en cache sont reduits.",
        ],
        "distractors": [
            "Le bureau est ferme les jours feries et les conges ne sont pas reportes a l annee suivante.",
            "La cantine a ajoute une caisse pour reduire la file d attente du dejeuner.",
        ],
    },
    {
        "query": "how does the verifier prevent serving a wrong cached answer",
        "relevant": [
            "A reused answer is only promoted after a deterministic check confirms it still satisfies the request.",
            "If the cached candidate fails verification the system falls back to a fresh provider call.",
        ],
        "facts": [
            "Promotion requires the verifier confidence to clear 0.88 before a cache hit is served.",
        ],
        "rel_chunks": [
            "The verifier re-checks a near-duplicate cache candidate and only serves it when it still answers the query.",
            "A mismatch demotes the cache entry and triggers a fresh call, so a wrong answer is never served.",
        ],
        "distractors": [
            "Cache memory in CPUs uses a hierarchy of L1 to L3, which is a different cache entirely.",
            "The verifier role on the compliance team signs off on quarterly audit paperwork.",
        ],
    },
]

# Generic filler — topic-agnostic, low information; always safe to drop. Reused across docs.
_FILLER = [
    "Anyway, that is roughly how things tend to go around here on most ordinary days I think.",
    "Honestly it was a pleasant and unremarkable afternoon outside the office for once.",
    "To be clear, none of this is especially surprising when you stop and think about it.",
    "There is not much more to add beyond what everyone already broadly understands.",
    "It all works out reasonably well in the end most of the time, more or less.",
    "We can revisit the finer points later if anybody actually feels strongly about them.",
    "As a side note, the weather has been fairly mild and the coffee was fine.",
    "Suffice it to say the general gist is about what you would expect overall.",
]

# Lexical traps — built from the query's own words but generic/off-topic, so HIGH literal overlap
# yet genuinely droppable. These are what break a heuristic that leans on query overlap alone.
_TRAP_TEMPLATES = [
    "Someone asked about {a} and {b} in the meeting, but we ran out of time to discuss it.",
    "The wiki has an old page mentioning {a} and {b} that nobody has updated in a long while.",
    "There is a backlog ticket titled {a} {b} that is parked behind higher priorities for now.",
]


def _seeded(seed: int) -> random.Random:
    return random.Random(seed)


def _query_terms(query: str) -> set[str]:
    return {t.lower() for t in semantic_terms(query, limit=96)}


def _trap_sentence(query: str, rng: random.Random) -> str:
    terms = [t for t in query.split() if len(t) > 3]
    a, b = (rng.choice(terms), rng.choice(terms)) if len(terms) >= 2 else ("topic", "detail")
    return rng.choice(_TRAP_TEMPLATES).format(a=a, b=b)


def _span_examples_for_doc(labelled: list[tuple[str, int]], query: str) -> list[dict[str, Any]]:
    """labelled = [(sentence, label)] with label 1 == safe to drop, 0 == keep. Computes the real
    span features (byte_compressor.scorer._span_features) for each sentence in document context."""
    from byte_compressor.scorer import _WORD_RE, _span_features

    sentences = [s for s, _ in labelled]
    sent_words = [[w.lower() for w in _WORD_RE.findall(s)] for s in sentences]
    n = len(sentences)
    doc_freq: Counter[str] = Counter()
    for words in sent_words:
        doc_freq.update(set(words))
    q_set = _query_terms(query)
    out: list[dict[str, Any]] = []
    for i, (_s, label) in enumerate(labelled):
        feats = _span_features(sentences[i], sent_words[i], index=i, n=n, doc_freq=doc_freq, q_set=q_set, token_count=len(sent_words[i]) or 1)
        out.append({"features": feats, "label": int(label), "weight": 1.0})
    return out


def compressor_training_examples(*, seed: int = 20260601, max_examples: int = 900) -> list[dict[str, Any]]:
    """Ground-truth (span features, keep/drop) examples across all topics + edge cases. Each doc is
    a shuffled mix of keep (relevant + facts), drop (filler + lexical traps) sentences at varied
    positions/lengths, so the model learns that keep == real content (idf / facts / topicality), not
    just literal query-word overlap (the trap cases) — which is where it beats the heuristic."""
    rng = _seeded(seed)
    examples: list[dict[str, Any]] = []
    for topic in _TOPICS:
        query = topic["query"]
        keepers = [(s, 0) for s in topic["relevant"]] + [(s, 0) for s in topic["facts"]]
        # Several documents per topic with different filler/trap mixes and orderings.
        for _ in range(6):
            droppers = [(rng.choice(_FILLER), 1) for _ in range(rng.randint(2, 4))]
            droppers += [(_trap_sentence(query, rng), 1) for _ in range(rng.randint(1, 2))]
            doc = keepers + droppers
            rng.shuffle(doc)
            examples.extend(_span_examples_for_doc(doc, query))
    rng.shuffle(examples)
    return examples[:max_examples]


def reranker_training_examples(*, seed: int = 20260601, max_examples: int = 700) -> list[dict[str, Any]]:
    """Ground-truth (chunk features, relevant/irrelevant) examples. For each topic a candidate set
    of relevant chunks (incl. a near-duplicate) plus distractors that share surface terms is scored
    by the REAL reranker (byte_rag.rerank_chunks) so the features match inference; the label is the
    constructed relevance. Distractors with high lexical overlap teach the model that relevance is
    fusion of signals, not raw term match."""
    from byte_rag import rerank_chunks

    rng = _seeded(seed + 1)
    examples: list[dict[str, Any]] = []
    for topic in _TOPICS:
        query = topic["query"]
        rel = list(topic["rel_chunks"])
        rel = [*rel, rel[0] + " (See the section above for the same point.)"] if rel else rel  # near-duplicate, still relevant
        base_dist = list(topic["distractors"])
        # Several candidate sets per topic with different distractor mixes; bm25/rank features shift
        # with the set, so the relevant chunks are NOT duplicate rows across variations.
        for _ in range(5):
            dist = base_dist + [_trap_sentence(query, rng) for _ in range(rng.randint(1, 2))] + [rng.choice(_FILLER)]
            chunks: list[dict[str, str]] = []
            label_by_id: dict[str, int] = {}
            for j, text in enumerate(rel):
                cid = f"r{j}"
                chunks.append({"id": cid, "source": f"docs/{j}.md", "text": text})
                label_by_id[cid] = 1
            for j, text in enumerate(dist):
                cid = f"d{j}"
                chunks.append({"id": cid, "source": f"misc/{j}.md", "text": text})
                label_by_id[cid] = 0
            rng.shuffle(chunks)
            ranked, _ = rerank_chunks(query, chunks)
            for r in ranked:
                feats = r.signals.get("features")
                rel_label = label_by_id.get(str(r.chunk.get("id")))
                if feats and rel_label is not None:
                    examples.append({"features": feats, "label": int(rel_label), "weight": 1.0})
    rng.shuffle(examples)
    return examples[:max_examples]


__all__ = ["compressor_training_examples", "reranker_training_examples"]
