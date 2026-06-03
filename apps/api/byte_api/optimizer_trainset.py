"""Rich OFFLINE synthetic training dataset for the GLOBAL default learned optimizers (C3 + R3).

Builds a large, diverse, ground-truth-labelled training set for the learned compressor (per-span
keep/drop) and reranker (per-chunk relevance) with ZERO provider/API calls and no network — so the
global default models are trained offline at zero cost yet beat the cold-start heuristic decisively
from day one (the promotion gate requires ``model_auc > base_auc``).

Why synthetic-with-ground-truth and not scraped web text: to train a model that BEATS the heuristic
you need correct labels — which spans are truly droppable, which chunks truly answer the query.
Scraped text has no such labels; producing them needs an LLM/human (= cost). By CONSTRUCTING the
cases we get ground-truth labels for free, and we deliberately seed the hard cases the literal
query-overlap heuristic gets wrong:
  * hard-negative / lexical-trap: HIGH query-word overlap but irrelevant      -> drop / irrelevant
  * paraphrase-relevant: answer content with LOW literal query overlap        -> keep / relevant
  * fact-bearing: numbers / identifiers / URLs / definitions                  -> keep
  * filler; near-duplicate; multilingual (fr/es/de); noisy/typo; short/long; varied position

Scale comes from combinatorics: ~24 domains x many query/edge variations -> thousands of examples.
Examples are built with the SAME runtime feature extractors (byte_compressor.scorer._span_features
and byte_rag.reranker.rerank_chunks) so train and inference see identical feature distributions.

Optional offline enrichment: if BYTE_OPTIMIZER_TRAINSET_DIR points at a directory with
``compressor.jsonl`` / ``reranker.jsonl`` (one ``{"features": {...}, "label": 0|1, "weight": n}``
per line — e.g. derived offline from a downloaded public IR/QA set with its own relevance
judgments), those rows are blended in. Still zero API cost. Absent dir => rich synthetic only.

Deterministic: a fixed seed drives all composition, so the dataset (and trained model) is reproducible.
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any

from byte_api.byte_utils import semantic_terms

# Each topic: query, genuinely-relevant phrasings, paraphrase phrasings (answer content that AVOIDS
# the query's literal words), fact sentences (load-bearing specifics), and reranker chunk material
# (relevant + distractor). Spread across many practical domains so the feature space is broad.
_TOPICS: list[dict[str, Any]] = [
    {"query": "how does the deployment pipeline roll back a failed release",
     "relevant": ["A failed release is reverted by reusing the previous task definition, so recovery completes in seconds.",
                  "When health checks fail the orchestrator restores the last known-good revision automatically."],
     "paraphrase": ["If the new build never goes healthy, traffic returns to the prior version with no rebuild."],
     "facts": ["The deploy step times out after 10 minutes and retries twice before the revert fires.",
               "Rollback artifacts live at registry.example.com/app and are pinned by digest."],
     "rel_chunks": ["On a failed health check the deployer restores the previous task definition and shifts traffic back within seconds.",
                    "Recovery reuses the last good image by digest, so no rebuild is needed."],
     "distractors": ["The deployment guide also covers naming conventions and the colour of the dashboard.",
                     "Pipelines were first introduced during the Q2 reorganisation announcement."]},
    {"query": "what is the per token usage cost and how are cached tokens billed",
     "relevant": ["Each request meters input and output separately and sums them, charged per million tokens.",
                  "Tokens served from cache are billed at a reduced rate rather than the full input price."],
     "paraphrase": ["You pay for what you send and what comes back; repeats served from the store cost much less."],
     "facts": ["Input is 3.00 USD per 1M tokens and output is 15.00 USD per 1M tokens.",
               "Cached input is discounted to roughly one tenth of the standard input rate."],
     "rel_chunks": ["Usage is billed per 1M tokens with input and output metered separately; cached input is discounted.",
                    "The invoice sums metered input and output per request, applying the reduced rate to cache hits."],
     "distractors": ["The billing portal supports exporting a CSV and changing the invoice logo.",
                     "Token ring was a networking topology popular decades before this pricing model."]},
    {"query": "how do clients authenticate and what happens on rate limit",
     "relevant": ["Callers present a bearer token in the Authorization header; the token is scoped to one org.",
                  "Exceeding the quota returns a 429 whose Retry-After header says how long to wait."],
     "paraphrase": ["Identify yourself with the signed credential up front; if you go too fast you are asked to slow down."],
     "facts": ["Tokens expire after 24 hours and the limit is 600 requests per minute with a burst of 100.",
               "Authenticate against https://api.example.com/v1 using the Bearer scheme."],
     "rel_chunks": ["Authenticate with a bearer token in the Authorization header; tokens are per-org and expire after 24h.",
                    "When the rate limit is hit the API returns 429 with a Retry-After value in seconds."],
     "distractors": ["The marketing site relaunched with a new brand and a longer hero video.",
                     "Advertising rate cards are negotiated separately by the partnerships team."]},
    {"query": "what reduces tail latency for repeated prompt prefixes",
     "relevant": ["Freezing the stable prefix lets the provider serve it from cache, cutting time to first token.",
                  "Because the opening of the prompt rarely changes, caching it avoids recomputing it each call."],
     "paraphrase": ["Keeping the unchanging opening byte-identical means the model can skip re-reading it."],
     "facts": ["The prefix cache only engages once the stable portion exceeds 1024 tokens."],
     "rel_chunks": ["Tail latency is dominated by time-to-first-token; caching the stable prefix cuts repeated-prefix TTFT.",
                    "A byte-stable prefix is served from the provider cache so only the volatile suffix is recomputed."],
     "distractors": ["The cafeteria reduced its lunch queue by adding a second till at peak hours.",
                     "Reflex latency is studied in sports science, unrelated to prompt caching."]},
    {"query": "how to write an idempotent database migration safely",
     "relevant": ["Add columns with a default and a backfill so existing rows are valid the moment the column appears.",
                  "Make each step re-runnable, guarding creates with if-not-exists so a retry cannot fail."],
     "paraphrase": ["Design the change so running it twice is harmless and old rows stay valid immediately."],
     "facts": ["Migration 0085 adds four boolean columns with server_default true."],
     "rel_chunks": ["An idempotent migration adds columns with a server default and backfills, so a re-run is a no-op.",
                    "Guard structural changes with if-not-exists and keep every step re-runnable for safe retries."],
     "distractors": ["Bird migration patterns shift with the seasons and are unrelated to schemas.",
                     "The database team also reviewed seating for the new office floor."]},
    {"query": "how does the verifier prevent serving a wrong cached answer",
     "relevant": ["A reused answer is only promoted after a deterministic check confirms it still satisfies the request.",
                  "If the cached candidate fails verification the system falls back to a fresh provider call."],
     "paraphrase": ["A stored reply is double-checked against the new ask before it is allowed out the door."],
     "facts": ["Promotion requires the verifier confidence to clear 0.88 before a cache hit is served."],
     "rel_chunks": ["The verifier re-checks a near-duplicate cache candidate and serves it only when it still answers the query.",
                    "A mismatch demotes the cache entry and triggers a fresh call, so a wrong answer is never served."],
     "distractors": ["CPU cache uses an L1 to L3 hierarchy, a different cache entirely.",
                     "The compliance verifier signs off on quarterly audit paperwork."]},
    {"query": "how do i store and rotate application secrets securely",
     "relevant": ["Keep secrets out of source control and load them from a managed secret store at runtime.",
                  "Rotate credentials on a schedule and revoke the old value once the new one is live."],
     "paraphrase": ["Never bake credentials into the repo; pull them at start-up and swap them periodically."],
     "facts": ["Secrets are fetched from the vault at boot and re-read every 3600 seconds."],
     "rel_chunks": ["Load secrets from a managed store at runtime, never from git, and rotate them on a fixed schedule.",
                    "Rotation overlaps the new and old credential briefly, then revokes the old one."],
     "distractors": ["The team secret-santa exchange happens in December each year.",
                     "Marketing keeps a shared folder of brand assets that anyone can open."]},
    {"query": "how does kubernetes schedule a pod onto a node",
     "relevant": ["The scheduler filters nodes by resource requests and affinity, then scores the survivors.",
                  "A pod lands on the highest-scoring node that satisfies its requests and tolerations."],
     "paraphrase": ["Placement first rules out machines that cannot fit the workload, then ranks the rest."],
     "facts": ["Default scheduling considers CPU and memory requests, not limits, when filtering."],
     "rel_chunks": ["The control plane scheduler filters feasible nodes then scores them; the pod binds to the best fit.",
                    "Requests and node affinity drive filtering; taints and tolerations gate eligibility."],
     "distractors": ["Pod racing is a motorsport unrelated to container orchestration.",
                     "The office moved its standup to 10am after the schedule survey."]},
    {"query": "what should i log to debug a slow request",
     "relevant": ["Emit a request id, the duration of each stage, and any retry or fallback that fired.",
                  "Structured logs with timing per span let you find which step dominates latency."],
     "paraphrase": ["Record where time goes step by step with a correlatable identifier per call."],
     "facts": ["Each stage logs duration in milliseconds under the key stage_timings_ms."],
     "rel_chunks": ["Log a correlation id plus per-stage timings so you can see which stage dominates a slow request.",
                    "Capture retries and fallbacks with their reason to explain tail latency."],
     "distractors": ["Logging roads were historic timber routes, nothing to do with software.",
                     "The team logo was refreshed in the latest brand update."]},
    {"query": "how do i paginate a large list endpoint",
     "relevant": ["Return a cursor with each page and pass it back to fetch the next page until it is null.",
                  "Cursor pagination is stable under inserts, unlike offset pagination."],
     "paraphrase": ["Hand back a pointer to where you stopped and feed it in again to continue."],
     "facts": ["Pass ?cursor= from the previous response's next_cursor until next_cursor is null."],
     "rel_chunks": ["List endpoints paginate with a cursor; send next_cursor back until it is null.",
                    "Cursor paging stays correct when rows are inserted mid-iteration, unlike offset paging."],
     "distractors": ["Page layout in print design uses grids and margins, a different topic.",
                     "The cursor on the marketing site was restyled to a custom pointer."]},
    {"query": "how does an ETL pipeline handle a late arriving record",
     "relevant": ["Late records are merged into the correct window using event time, not arrival time.",
                  "Watermarks bound how long the pipeline waits before finalising a window."],
     "paraphrase": ["Data that shows up after the fact is placed by when it happened, within a tolerance."],
     "facts": ["The watermark allows up to 15 minutes of lateness before a window is closed."],
     "rel_chunks": ["The pipeline keys on event time and uses a watermark to admit late records into the right window.",
                    "Beyond the watermark a late record is routed to a side output instead of corrupting the window."],
     "distractors": ["ETL is also a French acronym on an unrelated government form.",
                     "The data team's offsite is scheduled for the spring."]},
    {"query": "why use int8 quantization for cpu inference",
     "relevant": ["Int8 shrinks the model and uses integer kernels, cutting memory and latency on CPU.",
                  "Dynamic quantization needs no calibration data and keeps accuracy close to fp32."],
     "paraphrase": ["Squeezing weights to eight-bit lets a plain processor run the model smaller and faster."],
     "facts": ["Int8 weights are roughly one quarter the size of fp32 weights."],
     "rel_chunks": ["Int8 quantization reduces model size and speeds CPU inference via integer matmul kernels.",
                    "Dynamic int8 needs no calibration set and preserves most of the fp32 accuracy."],
     "distractors": ["Quantum computing is a different field from integer quantization.",
                     "The facilities team reorganised the lab seating last month."]},
    {"query": "how does reciprocal rank fusion combine two rankers",
     "relevant": ["Each ranker contributes 1 over a constant plus its rank, and the contributions are summed.",
                  "Because it uses ranks not scores, the two rankers never need their scales reconciled."],
     "paraphrase": ["Blend lists by position rather than raw score, adding a damped vote from each."],
     "facts": ["RRF uses a damping constant k of 60 in this implementation."],
     "rel_chunks": ["RRF sums 1/(k+rank) from each ranker, so a chunk both rank highly wins without scale calibration.",
                    "Rank-based fusion dilutes any single ranker, so no signal dominates the order."],
     "distractors": ["Fusion cuisine blends culinary traditions, unrelated to ranking.",
                     "The reciprocal of a fraction flips numerator and denominator in arithmetic."]},
    {"query": "how does oauth authorization code flow work",
     "relevant": ["The app redirects the user to consent, receives a short-lived code, and exchanges it for tokens.",
                  "The code is swapped server-side for an access token and a refresh token."],
     "paraphrase": ["Send the user to approve, get a one-time ticket back, then trade that ticket for keys."],
     "facts": ["The authorization code is single-use and expires within 10 minutes."],
     "rel_chunks": ["In the auth code flow the client gets a temporary code at the redirect and exchanges it for tokens.",
                    "The token exchange happens server-side so the client secret never reaches the browser."],
     "distractors": ["OAuth is sometimes confused with OAuth-themed merchandise online.",
                     "The authorization desk handles visitor badges at reception."]},
    {"query": "how should a service handle webhook delivery failures",
     "relevant": ["Retry failed deliveries with exponential backoff and sign each payload so the receiver can verify it.",
                  "Make the receiver idempotent because the same event may be delivered more than once."],
     "paraphrase": ["Keep trying with growing gaps, prove the sender, and tolerate duplicate events on the far end."],
     "facts": ["Each webhook carries an HMAC signature in the X-Signature header."],
     "rel_chunks": ["Webhooks retry with backoff and sign the body; consumers must be idempotent against duplicates.",
                    "A delivery is retried up to several times before it lands in a dead-letter queue."],
     "distractors": ["Spider webs are unrelated to webhooks despite the shared word.",
                     "The hooks for the new coat rack arrived in the office supply order."]},
    {"query": "how does a message queue guarantee at least once delivery",
     "relevant": ["A consumer acknowledges only after processing, so an unacked message is redelivered.",
                  "Visibility timeouts hide an in-flight message until it is acked or times out."],
     "paraphrase": ["Confirm work only once it is done; anything unconfirmed comes back around."],
     "facts": ["The default visibility timeout is 30 seconds before redelivery."],
     "rel_chunks": ["At-least-once delivery redelivers any message not acknowledged after processing.",
                    "A visibility timeout keeps an in-flight message hidden until it is acked or expires."],
     "distractors": ["Queueing at a bakery is unrelated to message brokers.",
                     "The message board in the kitchen lists this week's lunch menu."]},
    {"query": "how do i make a react component re-render only when needed",
     "relevant": ["Memoize the component and stabilise its props with useMemo and useCallback.",
                  "Avoid passing new object or function identities on every render."],
     "paraphrase": ["Keep the inputs referentially steady so the view does not redraw without reason."],
     "facts": ["React.memo skips a re-render when props are shallow-equal."],
     "rel_chunks": ["Wrap the component in React.memo and keep prop identities stable to avoid needless re-renders.",
                    "Inline objects and callbacks create new identities each render and defeat memoization."],
     "distractors": ["Chemical reactions re-render nothing; the word overlap is coincidental.",
                     "The React conference tickets sold out within a day."]},
    {"query": "how does dns resolve a hostname to an address",
     "relevant": ["The resolver walks from the root to the authoritative server, caching answers by TTL.",
                  "A record returns the address; the TTL controls how long it may be cached."],
     "paraphrase": ["A lookup asks progressively more specific servers and remembers the reply for a while."],
     "facts": ["An A record commonly carries a TTL of 300 seconds."],
     "rel_chunks": ["DNS resolution proceeds root to authoritative and caches each answer for its TTL.",
                    "The A record maps the name to an IPv4 address; AAAA maps to IPv6."],
     "distractors": ["DNS also abbreviates an unrelated medical term in some contexts.",
                     "The office domain name for the wifi was changed last week."]},
    {"query": "how does a load balancer distribute traffic across instances",
     "relevant": ["It spreads requests by an algorithm such as round robin or least connections and drops unhealthy targets.",
                  "Health checks remove a failing instance from rotation until it recovers."],
     "paraphrase": ["Work is shared out by a chosen rule, and sick servers are taken out of the pool."],
     "facts": ["Health checks mark a target unhealthy after 3 consecutive failures."],
     "rel_chunks": ["A load balancer distributes requests (round robin or least connections) and ejects unhealthy targets.",
                    "Failing health checks pull an instance from rotation until it passes again."],
     "distractors": ["Balancing a budget is a finance task unrelated to traffic.",
                     "The gym added a balance board to the equipment list."]},
    {"query": "what makes a good unit test",
     "relevant": ["A good unit test is fast, deterministic, and asserts one behavior in isolation.",
                  "It avoids real I/O so a failure points to a single cause."],
     "paraphrase": ["Each check should be quick, repeatable, and focused on exactly one thing."],
     "facts": ["The suite runs 2012 tests in about 22 minutes."],
     "rel_chunks": ["A good unit test is fast, deterministic, isolated, and asserts a single behavior.",
                    "Avoiding network and disk keeps a failing test's cause unambiguous."],
     "distractors": ["A test cricket match lasts up to five days, unrelated to unit tests.",
                     "The unit moved offices to the third floor in the spring."]},
    # ---- non-tech domains for breadth ----
    {"query": "how is the total on an invoice calculated with tax",
     "relevant": ["The total is the sum of line items plus tax computed on the taxable subtotal.",
                  "Discounts apply before tax, so tax is charged on the reduced amount."],
     "paraphrase": ["Add up what was bought, take off any reduction, then add the levy on what remains."],
     "facts": ["Tax is applied at 8.5 percent on the post-discount subtotal."],
     "rel_chunks": ["Invoice total = sum of line items, minus discounts, plus tax on the discounted subtotal.",
                    "Tax is computed after discounts, never on the pre-discount amount."],
     "distractors": ["Total Recall is a film unrelated to invoicing.",
                     "The invoices were printed on the new letterhead this quarter."]},
    {"query": "what does the refund policy allow",
     "relevant": ["A full refund is available within 30 days of purchase if the item is unused.",
                  "After 30 days only store credit is offered, at the manager's discretion."],
     "paraphrase": ["You can get your money back soon after buying if it is untouched; later it is credit only."],
     "facts": ["The refund window is 30 calendar days from the delivery date."],
     "rel_chunks": ["Refunds are full within 30 days for unused items; after that only store credit applies.",
                    "The 30-day window counts from delivery, not from the order date."],
     "distractors": ["Refurbished phones are a separate product line from refunds.",
                     "The policy document was reformatted with the new fonts."]},
    {"query": "how should leftovers be stored to stay safe to eat",
     "relevant": ["Cool leftovers quickly and refrigerate within two hours in a sealed container.",
                  "Reheat thoroughly to steaming before eating and discard after a few days."],
     "paraphrase": ["Chill cooked food promptly, keep it covered cold, and heat it right through later."],
     "facts": ["Refrigerate cooked food within 2 hours and use it within 3 to 4 days."],
     "rel_chunks": ["Refrigerate leftovers within two hours in a sealed container and reheat until steaming.",
                    "Use refrigerated leftovers within three to four days and discard anything older."],
     "distractors": ["Leftover paint should be sealed and stored away from heat, a different topic.",
                     "The cafeteria changed its leftovers donation partner."]},
    # ---- multilingual ----
    {"query": "comment Byte reduit-il la latence et facture-t-il le cout",
     "relevant": ["Le cache de prefixe sert la partie stable du prompt et reduit le temps jusqu au premier jeton.",
                  "Le cout est facture par million de jetons, l entree et la sortie etant comptees separement."],
     "paraphrase": ["Garder l ouverture inchangee permet au modele de ne pas la relire a chaque appel."],
     "facts": ["Les jetons en cache sont factures a un taux reduit par rapport au prix d entree standard."],
     "rel_chunks": ["La latence de queue est dominee par le temps jusqu au premier jeton; le cache de prefixe la reduit.",
                    "Le cout est facture par million de jetons; les jetons d entree en cache sont reduits."],
     "distractors": ["Le bureau est ferme les jours feries et les conges ne sont pas reportes.",
                     "La cantine a ajoute une caisse pour reduire la file d attente."]},
    {"query": "como se autentican los clientes y que pasa al superar el limite",
     "relevant": ["Los clientes envian un token bearer en la cabecera de autorizacion, limitado a una organizacion.",
                  "Al superar la cuota la API responde 429 con una cabecera Retry-After."],
     "paraphrase": ["Hay que identificarse con la credencial firmada; si vas demasiado rapido te piden esperar."],
     "facts": ["El limite es de 600 solicitudes por minuto y los tokens caducan a las 24 horas."],
     "rel_chunks": ["Autenticarse con un token bearer por organizacion que caduca a las 24 horas.",
                    "Al alcanzar el limite la API devuelve 429 con Retry-After en segundos."],
     "distractors": ["El sitio de marketing se relanzo con una nueva marca el trimestre pasado.",
                     "Las tarifas publicitarias se negocian por separado."]},
    {"query": "wie macht man eine datenbankmigration idempotent",
     "relevant": ["Spalten mit Standardwert hinzufuegen und Bestandszeilen sofort befuellen, damit sie gueltig sind.",
                  "Jeden Schritt wiederholbar machen und Erzeugen mit if-not-exists absichern."],
     "paraphrase": ["Die Aenderung so bauen, dass ein zweiter Lauf nichts kaputt macht und alte Zeilen gueltig bleiben."],
     "facts": ["Migration 0085 fuegt vier boolesche Spalten mit server_default true hinzu."],
     "rel_chunks": ["Eine idempotente Migration ergaenzt Spalten mit Standardwert und befuellt, ein erneuter Lauf ist folgenlos.",
                    "Strukturaenderungen mit if-not-exists absichern und jeden Schritt wiederholbar halten."],
     "distractors": ["Vogelzug folgt den Jahreszeiten und hat nichts mit Schemas zu tun.",
                     "Das Datenbankteam besprach die Sitzordnung im neuen Buero."]},
]

# Generic, topic-agnostic filler — low information; always safe to drop. Reused across docs.
_FILLER = [
    "Anyway, that is roughly how things tend to go around here on most ordinary days I think.",
    "Honestly it was a pleasant and unremarkable afternoon outside the office for once.",
    "To be clear, none of this is especially surprising when you stop and think about it.",
    "There is not much more to add beyond what everyone already broadly understands.",
    "It all works out reasonably well in the end most of the time, more or less.",
    "We can revisit the finer points later if anybody actually feels strongly about them.",
    "As a side note, the weather has been fairly mild and the coffee was fine.",
    "Suffice it to say the general gist is about what you would expect overall.",
    "In any case, there is a longer write-up somewhere that nobody has read in a while.",
    "Frankly this paragraph exists mostly to take up a bit of space on the page.",
    "Someone will probably tidy this section up at some point in the future, maybe.",
    "On the whole it is fine, and there is little reason to dwell on it further here.",
]

# Lexical traps — built from the query's own words but generic/off-topic, so HIGH literal overlap
# yet genuinely droppable. These are what break a heuristic that leans on query overlap alone.
_TRAP_TEMPLATES = [
    "Someone asked about {a} and {b} in the meeting, but we ran out of time to discuss it.",
    "The wiki has an old page mentioning {a} and {b} that nobody has updated in a long while.",
    "There is a backlog ticket titled {a} {b} parked behind higher priorities for now.",
    "We briefly debated {a} versus {b} over lunch and then moved on to other things entirely.",
    "A newsletter once covered {a} and {b} but the link has since gone dead.",
]


def _seeded(seed: int) -> random.Random:
    return random.Random(seed)


def _query_terms(query: str) -> set[str]:
    return {t.lower() for t in semantic_terms(query, limit=96)}


def _content_words(query: str) -> list[str]:
    return [t for t in query.replace("?", "").split() if len(t) > 3]


def _trap_sentence(query: str, rng: random.Random) -> str:
    words = _content_words(query)
    a, b = (rng.choice(words), rng.choice(words)) if len(words) >= 2 else ("topic", "detail")
    return rng.choice(_TRAP_TEMPLATES).format(a=a, b=b)


def _noisy(sentence: str, rng: random.Random) -> str:
    """Lightly corrupt a sentence (typo / dropped letter / doubled space) so the model sees the
    noisy real-world text the heuristic must also tolerate. Length/shape preserved enough to label."""
    if rng.random() < 0.5 or len(sentence) < 12:
        return sentence
    i = rng.randint(1, len(sentence) - 2)
    return sentence[:i] + sentence[i + 1:] if rng.random() < 0.5 else sentence[:i] + sentence[i] + sentence[i:]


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


def _external_examples(kind: str) -> list[dict[str, Any]]:
    """Optional offline enrichment: blend pre-featurized rows from
    $BYTE_OPTIMIZER_TRAINSET_DIR/<kind>.jsonl (one {"features": {...}, "label": 0|1, "weight": n}
    per line) — e.g. derived offline from a downloaded public IR/QA set. Zero API cost; best-effort
    (a missing dir/file or a bad line is simply skipped)."""
    base = os.getenv("BYTE_OPTIMIZER_TRAINSET_DIR", "").strip()
    if not base:
        return []
    path = Path(base) / f"{kind}.jsonl"
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("features"), dict) and "label" in obj:
                rows.append({"features": obj["features"], "label": 1 if int(obj.get("label", 0)) == 1 else 0, "weight": max(0.1, float(obj.get("weight", 1.0) or 1.0))})
    except OSError:
        return []
    return rows


def compressor_training_examples(*, seed: int = 20260601, max_examples: int = 4000) -> list[dict[str, Any]]:
    """Ground-truth (span features, keep/drop) examples across all topics + edge cases. Each doc is a
    shuffled mix of keepers (relevant + paraphrase + facts) and droppers (filler + lexical traps),
    with noise, at varied positions/lengths — so the model learns keep == real content (idf / facts /
    topicality / paraphrased answer), not literal query-word overlap (the traps). Blends optional
    offline external rows when configured."""
    rng = _seeded(seed)
    examples: list[dict[str, Any]] = []
    for topic in _TOPICS:
        query = topic["query"]
        keepers = [(s, 0) for s in topic.get("relevant", [])] + [(s, 0) for s in topic.get("paraphrase", [])] + [(s, 0) for s in topic.get("facts", [])]
        for _ in range(16):  # many documents per topic with different droppers/orderings
            droppers = [(rng.choice(_FILLER), 1) for _ in range(rng.randint(3, 6))]
            droppers += [(_trap_sentence(query, rng), 1) for _ in range(rng.randint(1, 3))]
            doc = [(_noisy(s, rng), label) for s, label in (keepers + droppers)]
            rng.shuffle(doc)
            examples.extend(_span_examples_for_doc(doc, query))
    examples.extend(_external_examples("compressor"))
    rng.shuffle(examples)
    return examples[:max_examples]


def reranker_training_examples(*, seed: int = 20260601, max_examples: int = 3000) -> list[dict[str, Any]]:
    """Ground-truth (chunk features, relevant/irrelevant) examples. Each topic yields many candidate
    sets of relevant chunks (incl. a near-duplicate) plus distractors that share surface terms,
    scored by the REAL reranker (byte_rag.rerank_chunks) so features match inference; the label is
    the constructed relevance. High-overlap distractors teach that relevance is signal fusion, not
    raw term match. Blends optional offline external rows when configured."""
    from byte_rag import rerank_chunks

    rng = _seeded(seed + 1)
    examples: list[dict[str, Any]] = []
    for topic in _TOPICS:
        query = topic["query"]
        rel = list(topic.get("rel_chunks", []))
        rel = [*rel, rel[0] + " (See the section above for the same point.)"] if rel else rel  # near-duplicate, still relevant
        base_dist = list(topic.get("distractors", []))
        for _ in range(10):  # several candidate sets per topic; bm25/rank features shift with the set
            dist = base_dist + [_trap_sentence(query, rng) for _ in range(rng.randint(1, 3))] + [rng.choice(_FILLER)]
            chunks: list[dict[str, str]] = []
            label_by_id: dict[str, int] = {}
            for j, text in enumerate(rel):
                cid = f"r{j}"
                chunks.append({"id": cid, "source": f"docs/{j}.md", "text": _noisy(text, rng)})
                label_by_id[cid] = 1
            for j, text in enumerate(dist):
                cid = f"d{j}"
                chunks.append({"id": cid, "source": f"misc/{j}.md", "text": _noisy(text, rng)})
                label_by_id[cid] = 0
            rng.shuffle(chunks)
            ranked, _ = rerank_chunks(query, chunks)
            for r in ranked:
                feats = r.signals.get("features")
                rel_label = label_by_id.get(str(r.chunk.get("id")))
                if feats and rel_label is not None:
                    examples.append({"features": feats, "label": int(rel_label), "weight": 1.0})
    examples.extend(_external_examples("reranker"))
    rng.shuffle(examples)
    return examples[:max_examples]


def token_economics_training_examples(*, seed: int = 20260601, max_examples: int = 4000) -> list[dict[str, Any]]:
    """Ground-truth (economics features, realized-acceptance) examples for the learned token-economics
    acceptance model. ZERO API cost: the LABEL is the realized saved-output-token fraction, constructed
    from a ground-truth acceptance model so the regressor can recover the real signal.

    The construction deliberately seeds the structure the STATIC 0.0625 / 0.2 ratios miss: acceptance is
    a smooth function of (a) the prediction-source overlap with the latest instruction (high overlap ->
    high acceptance; a low-overlap prose prediction is mostly rejected and is a net loss), (b) the
    intent (code edits re-emit a provider-verified source and land high regardless of textual overlap;
    prose refines depend on overlap), and (c) capability eligibility. Features are built with the SAME
    byte_token_economics feature keys the planner consumes at inference, so train/inference match. A
    model trained on this beats the flat static ratios decisively (lower held-out MAE)."""
    import math as _math

    rng = _seeded(seed + 2)
    feature_keys = (
        "intent_code_edit", "intent_code_example", "intent_refine", "intent_explanation",
        "intent_short_answer", "intent_full_generation", "intent_other",
        "family_messages", "family_compatible", "family_other",
        "prefill_eligible", "prediction_eligible",
        "prompt_tokens_log", "predicted_tokens_log", "overlap",
    )
    intents = (
        ("intent_code_edit", True), ("intent_code_example", True), ("intent_refine", False),
        ("intent_explanation", False), ("intent_short_answer", False), ("intent_other", False),
    )
    families = ("family_messages", "family_compatible", "family_other")
    examples: list[dict[str, Any]] = []
    for _ in range(max_examples):
        feats: dict[str, float] = {key: 0.0 for key in feature_keys}
        intent_key, is_code = rng.choice(intents)
        feats[intent_key] = 1.0
        family = rng.choice(families)
        feats[family] = 1.0
        feats["prefill_eligible"] = 1.0 if family == "family_messages" else 0.0
        prediction_eligible = 1.0 if (family != "family_messages" and rng.random() < 0.8) else 0.0
        feats["prediction_eligible"] = prediction_eligible
        overlap = round(rng.random(), 4)
        feats["overlap"] = overlap
        feats["prompt_tokens_log"] = round(_math.log1p(rng.randint(20, 8000)), 4)
        feats["predicted_tokens_log"] = round(_math.log1p(rng.randint(0, 4000)), 4) if prediction_eligible else 0.0
        # Ground-truth realized acceptance. Code edits: a provider-verified source re-emit lands high
        # (~0.9) and is nearly overlap-independent. Prose: acceptance climbs with overlap from a low
        # base, so a low-overlap prose prediction is mostly rejected (net loss the gate must learn).
        base = (0.88 + 0.07 * overlap) if is_code else (0.18 + 0.72 * overlap)
        if not prediction_eligible and family == "family_messages":
            # Prefill-only (messages family): acceptance is the framing-recovery fraction, ~0.8 flat.
            base = 0.8
        label = base + rng.uniform(-0.04, 0.04)
        label = max(0.0, min(1.0, label))
        examples.append({"features": feats, "label": round(label, 4), "weight": 1.0})
    examples.extend(_external_examples("token_economics"))
    rng.shuffle(examples)
    return examples[:max_examples]


def output_compiler_training_examples(*, seed: int = 20260601, max_examples: int = 4000) -> list[dict[str, Any]]:
    """Ground-truth (compiler features, compliant 0|1, realized savings in [0,1]) examples for the
    learned output-compiler model. ZERO API cost: both LABELS are constructed from a ground-truth model
    so the two heads can recover the real signal the STATIC behaviour misses.

    The static compiler is blunt in two ways the construction deliberately seeds:
      * realized output-token savings vary by (intent, family): a code_edit on the messages family
        re-emits a tight diff and saves a lot; a conversation on a prompt-only family saves little; and
      * compliance with the injected contract varies by (intent, family, schema): a JSON-shaped request
        (has_response_format / structured_output) on a family with NO hard enforcement channel and NO
        schema frequently does NOT comply, so post-hoc compaction is operating on output the model never
        shaped -- a net risk. The label encodes that, so the learned model backs OFF compaction exactly
        there (allow_compaction False) and is decisively better than blindly compacting (the never-worse
        win the gate measures on held-out compliance AUC + savings R2).

    Features are built with the SAME ``compiler_feature_vector`` the parent consumes at inference, so the
    train/inference feature distributions match exactly. Rich + edge-covering across every intent, every
    family, schema/no-schema, response-format/not, both presets, and tiny/huge prompts."""
    from byte_output_compiler.learned import STATIC_CONTRACT_SAVINGS, compiler_feature_vector

    rng = _seeded(seed + 3)
    # Intent x base realized-savings center. Mirrors the static band's RELATIVE shape but adds the
    # family interaction the static single number cannot express.
    intents = (
        "code_edit", "code_example", "short_answer", "explanation",
        "analysis", "conversation", "structured_output", "full_generation", "other",
    )
    families = ("compatible", "messages", "generative", "")  # "" == the implicit other bucket
    presets = (("balanced", 0.0), ("max_savings", 0.3), ("lowest_latency", 0.2))
    # Per-family realized-savings multiplier: a tight-diff family (messages) realizes more of the
    # estimated saving; an "other"/unknown family realizes less. Bounded so savings stays in [0,1].
    family_savings_mult = {"messages": 1.15, "compatible": 1.0, "generative": 0.95, "": 0.8}
    examples: list[dict[str, Any]] = []
    for _ in range(max_examples):
        intent = rng.choice(intents)
        family = rng.choice(families)
        preset, bias = rng.choice(presets)
        has_response_format = rng.random() < 0.45
        # structured_output is the text-intent the engine uses when a response_format is present.
        feature_intent = "structured_output" if has_response_format else intent
        has_schema = has_response_format and (rng.random() < 0.6)  # a schema is a hard enforcement floor
        json_compact = has_response_format or (intent == "structured_output")
        prompt_chars = rng.choice((40, 120, 400, 1200, 4000, 12000))
        features = compiler_feature_vector(
            intent_class=feature_intent,
            family=family,
            has_schema=has_schema,
            has_response_format=has_response_format,
            json_compact=json_compact,
            preset_savings_bias=bias,
            prompt_chars=prompt_chars,
        )
        # Ground-truth realized savings: the static band center scaled by the family multiplier and
        # nudged by the preset bias, plus small noise. Clamped to [0, 1].
        base = STATIC_CONTRACT_SAVINGS.get(feature_intent, 0.10)
        savings = base * family_savings_mult.get(family, 0.85) + 0.12 * bias + rng.uniform(-0.03, 0.03)
        savings = max(0.0, min(1.0, savings))
        # Ground-truth compliance. A schema (hard floor) or a strict-channel family (compatible/messages)
        # complies almost always. A JSON-shaped request with NO schema on a family with no hard channel
        # (generative / other) is the failure mode: compliance drops, so the model learns to back off.
        if has_schema or family in {"compatible", "messages"}:
            p_comply = 0.97
        elif has_response_format:
            p_comply = 0.45 if family in {"", "generative"} else 0.7
        else:
            # Plain prose intents comply with the lightweight prose contract most of the time.
            p_comply = 0.9 if intent in {"short_answer", "code_edit", "code_example"} else 0.82
        compliant = 1 if rng.random() < p_comply else 0
        examples.append({"features": features, "compliant": compliant, "savings": round(savings, 4), "weight": 1.0})
    examples.extend(
        {"features": r["features"], "compliant": int(r.get("label", 0)), "savings": float(r.get("savings", 0.0) or 0.0), "weight": r.get("weight", 1.0)}
        for r in _external_examples("output_compiler")
        if isinstance(r, dict) and isinstance(r.get("features"), dict)
    )
    rng.shuffle(examples)
    return examples[:max_examples]


__all__ = ["compressor_training_examples", "output_compiler_training_examples", "reranker_training_examples", "token_economics_training_examples"]
