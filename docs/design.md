# GatedSemanticCache — Design Document

*Location: `docs/design.md`*
*Status: Public design overview for version 0.1.0*

---

## Overview

GatedSemanticCache is a precision-first LLM response cache built around a single thesis: **similarity is not safety**. Cosine similarity between query embeddings is a necessary but not sufficient condition for a safe cache hit. Two queries can score 0.99 cosine similarity and require entirely different answers — "Should I buy AAPL?" vs. "Should I sell AAPL?" is the canonical example, but the failure modes are systematic and predictable.

The serving path is fail-safe: exact lookup first, routing before vector
retrieval, scoped nearest-neighbor retrieval, deterministic post-retrieval
gates, and an optional bounded judge. Any uncertainty becomes a cache miss.
The current implementation eagerly computes a lightweight structured
representation after an exact miss so it is available for gating, tracing, and
possible insertion; the structure does not influence ANN retrieval itself.

```
Incoming query
      │
      ▼
[1] Exact Match              ← hash lookup, O(1), no embedding call
      │ miss
      ▼
    Lightweight Extraction   ← eager metadata for gates, trace, and insertion
      │
      ▼
[2] Routing Classifier       ← is this query safe to cache at all?
      │ cacheable
      ▼
[3] Scoped ANN Retrieval     ← vector search → top candidate + cosine scores
      │ candidates
      ▼
[4] Structured + Facet Gates ← reject conflicting identifiers or constraints
      │ a candidate passes all gates
      ▼
[5] Neighbor Judge           ← optional bounded verdict for ambiguous candidates
      │
      ▼
   CACHE_HIT / CACHE_MISS
```

**The design bias is explicit:** a missed cache hit costs one additional LLM call — latency and token spend. A wrong cache hit returns an incorrect answer — in finance, healthcare, and banking domains, potentially a harmful one. Every stage biases hard toward the miss.

---

## Stage 1 — Exact Match

### Mechanism

The incoming query is normalized, combined with namespace and exact-scope
metadata, and SHA-256 hashed. The default durable implementation looks up the
key in SQLite; in-memory stores and custom persistence adapters are also
supported.

```python
def _exact_match(self, query: str) -> CacheEntry | None:
    key = hashlib.sha256(self._normalize(query).encode()).hexdigest()
    return self.store.get(key)
```

### Why it exists

Pure string equality is the cheapest possible check. A significant fraction of LLM application traffic is repeat submissions: user refreshes, client retries, scripted polling, multi-agent fan-out where several agents issue the same sub-query in parallel. This stage handles all of them before any embedding call is made.

### What it catches / misses

Catches byte-for-byte identical queries and near-identical queries that differ only in whitespace or casing. Misses paraphrases — which is exactly what the remaining pipeline handles.

---

## Stage 2 — Routing Classifier

### Mechanism

A lightweight classifier reads the query and routes it into one of four
categories before any embedding is computed.

| Category | Routing decision | What happens |
|---|---|---|
| `SKIP_CACHE` | Bypass all caching entirely | LLM is called directly; result is not stored |
| `EXACT_ONLY` | Permit only an exact or exact-anchor reuse | No ANN lookup |
| `THREAD_SCOPED_ONLY` | Require caller-provided thread scope | Semantic reuse stays inside that thread |
| `SEMANTIC_OK` | Full semantic pipeline | Proceed to scoped ANN retrieval |

### `SKIP_CACHE` — examples and rationale

These queries are inherently unsafe to cache regardless of how similar they are to prior queries:

```
"What is today's price of AAPL?"          → real-time; answer changes every second
"What are my current account balances?"    → user-personalized; scoped to session
"Execute a market order for 100 shares"    → an action, not an information query
"What did I ask you five minutes ago?"     → conversational state
"What are the latest Fed minutes saying?"  → freshness-sensitive
```

Returning a cached response for any of these would be actively incorrect. `SKIP_CACHE` is not a failure mode — it is the correct classification for a real class of queries.

### `EXACT_ONLY` — examples

Queries where the answer is sensitive to specific identifier tokens. Paraphrase matching is dangerous because a similar query may involve a different entity, amount, or direction:

```
"What is the margin requirement for TSLA options?"
"What is the current yield on the 10-year Treasury?"
"Is metformin contraindicated with renal impairment?"
"What are the tax implications of selling my 401(k) before 59½?"
```

### `SEMANTIC_OK` — examples

Timeless, user-agnostic, factual or procedural queries. Safe for full semantic matching:

```
"How does compound interest work?"
"Explain the difference between a Roth IRA and a traditional IRA."
"What is a credit default swap?"
"How do I calculate the Sharpe ratio?"
```

---

## Supporting Pass — Structure Extraction

### Mechanism

Before the vector search, the pipeline runs a lightweight extraction pass on the incoming query to produce a structured representation of its key semantic identifiers. This is intentionally shallow — targeted regex and pattern matching, not a full NLP parse.

```python
@dataclass
class StructuredQuery:
    normalized_text: str
    anchors: tuple[str, ...]
    constraints: tuple[Constraint, ...]  # IDs, bounds, dimensions, quantities, dates, categories
    ambiguity_flags: tuple[str, ...]
    confidence: float
```

At **index time**, the cache stores a critical structured signature, identifier
pairs, and lightweight query facets alongside the embedding. The lookup path
compares incoming structure with that metadata and does not re-extract the
cached query.

### Why extraction is necessary

`text-embedding-3-small` compresses queries into 1536-dimensional vectors that encode semantic meaning. The compression is lossy in specific, predictable ways that are well-documented failure modes of dense embedding models:

**Negation blindness.** Negation words (`not`, `no`, `never`, `without`) are low-TF tokens that shift an embedding only marginally. "Does aspirin interact with warfarin?" and "Does aspirin *not* interact with warfarin?" can score cosine 0.96+.

**Numerical downweighting.** Numbers are high-frequency, low-specificity tokens; they contribute little to the semantic direction of the embedding vector. "Invest $10,000 in index funds" and "Invest $1,000,000 in index funds" produce nearly identical embeddings.

**Entity substitution.** "What is the P/E ratio of AAPL?" and "What is the P/E ratio of TSLA?" differ by one token. The surrounding semantic frame is identical; cosine similarity is very high.

**Polarity blindness.** "Buy AAPL" and "Sell AAPL" embed similarly because `buy` and `sell` exist in similar semantic neighborhoods in the embedding space.

Structured constraints and query facets make these differences explicit and
machine-comparable, so Stage 5 can reject unsafe candidates.

---

## Stage 3 — Embedding Similarity

### Mechanism

The normalized query is embedded and used to query a namespace- and
scope-filtered vector index. The default CLI uses
`text-embedding-3-small`; the local durable backend stores a FAISS snapshot.
Retrieval returns candidates and cosine scores, but similarity alone never
authorizes reuse.

### Threshold zones

Cosine scores are interpreted in three bands:

| Band | Score range | What happens |
|---|---|---|
| Clear miss | < 0.70 | `CACHE_MISS` — below the default low watermark |
| Gray zone | 0.70 – < 0.86 | Requires deterministic gates and a configured judge |
| Clear hit | ≥ 0.86 | May reuse only after scope, metadata, margin, and deterministic gates pass |

Candidates below the clear-miss threshold are dropped from the pool. Remaining candidates are passed to Stage 5.

### Why the gray zone exists

Raising the threshold toward 1.0 reduces false positives but collapses the hit rate: safe paraphrases routinely score 0.88–0.95. Lowering it too far increases false positives. The gray zone is the range where cosine alone cannot make a confident decision — it is exactly the range where the LLM judge earns its cost.

### Why not just use a higher threshold to avoid the judge entirely?

Because structural failure modes appear throughout the score range — including
above 0.99. A high threshold does not eliminate them; it trades recall for a
false sense of precision. Deterministic gates handle known conflicts, while the
optional judge handles bounded residual ambiguity.

---

## Stage 4 — Facet Gates

### Mechanism

The structured reuse gate compares high-confidence critical signatures and
identifier metadata. Query-facet and constraint-risk checks then look for
protected-token, quantity, negation, filter, and question-focus conflicts.
Any conflict rejects the candidate regardless of cosine score.

```python
if reason := structured_reuse_gate(incoming_structure, candidate):
    return CACHE_MISS
if reason := facet_conflict_reason(query, candidate):
    return CACHE_MISS
if reason := constraint_risk_reason(query, candidate, incoming_structure):
    return judge_if_configured_else_miss()
```

If all candidates in the pool fail the gates, the result is a `CACHE_MISS` and the LLM is called.

If a candidate passes all gates and its cosine score is in the clear-hit band
(at least 0.86 by default), it may become a `CACHE_HIT`.

If it is in the default 0.70–0.86 gray zone, reuse requires the optional
neighbor judge; without a judge, the safe result is a miss.

### How gates differ from structure extraction

Structure extraction **produces** constraints and confidence metadata. The
post-retrieval gates **enforce** conflicts while accounting for extraction
confidence. The two-step design keeps best-effort parsing separate from the
reuse decision.

The gates are intentionally conservative. A false gate rejection (blocking a valid cache hit because an entity was not extracted) is harmless — the LLM is called and answers correctly. A gate that silently allows a mismatched entity through would be a correctness failure.

### Gate failure examples

**Entity gate — correct rejection:**
```
Incoming:  "What's the yield on the AAPL 2026 bond?"  → entities: {AAPL}
Candidate: "What's the yield on the TSLA 2026 bond?"  → entities: {TSLA}
Cosine:    0.971  ← would pass threshold
Gate:      ❌ ENTITY MISMATCH → CACHE_MISS
```

**Polarity gate — correct rejection:**
```
Incoming:  "Should I go long on USD/JPY?"    → polarity: LONG
Candidate: "Should I go short on USD/JPY?"   → polarity: SHORT
Cosine:    0.994  ← would pass threshold
Gate:      ❌ POLARITY MISMATCH → CACHE_MISS
```

**Negation gate — correct rejection:**
```
Incoming:  "Is metformin contraindicated with alcohol?"        → negation: false
Candidate: "Is metformin NOT contraindicated with alcohol?"    → negation: true
Cosine:    0.963
Gate:      ❌ NEGATION MISMATCH → CACHE_MISS
```

**Numeric gate — correct rejection:**
```
Incoming:  "What's the capital gains tax on a $500,000 gain?"  → numerics: [500000]
Candidate: "What's the capital gains tax on a $50,000 gain?"   → numerics: [50000]
Cosine:    0.988
Gate:      ❌ NUMERIC MISMATCH → CACHE_MISS
```

---

## Stage 5 — Bounded Gray-Zone LLM Judge

### Mechanism

When an eligible candidate still requires disambiguation, an optional judge is
prompted for a strictly constrained reuse verdict:

```
Cached query: [cached query]
Cached answer preview: [bounded preview]
New query: [incoming query]

Return JSON:
{"reuse": true|false, "reason": "short_reason"}
```

Malformed output, timeout, provider failure, or an explicit negative verdict
fails safe to a live answer.

### How cost is bounded

The judge is post-retrieval only and optional. Callers can cap invocations per
request, set a timeout, bound cached-answer previews, skip judging above a
similarity ceiling, and skip it when the top candidate has a clear margin.
Actual latency, cost, and invocation rate depend on the configured provider and
workload and must be measured rather than assumed.

### What the judge catches

Residual semantic ambiguity that gates cannot express — cases where all identifiers match but the questions differ in intent:

```
Q1: "What are the risks of leveraged ETFs for long-term investors?"
Q2: "What are the benefits of leveraged ETFs for long-term investors?"
Entities: {} ✓  |  Polarity: NEUTRAL ✓  |  Negation: false ✓
Cosine: 0.87 (gray zone)
Judge: reuse=false  ← risks ≠ benefits
```

```
Q1: "How does dollar-cost averaging reduce portfolio volatility?"
Q2: "In what way does DCA help smooth out market timing risk?"
Entities: {} ✓  |  Polarity: NEUTRAL ✓  |  Negation: false ✓
Cosine: 0.85 (gray zone)
Judge: reuse=true  ← same concept, same answer
```

---

## End-to-End Worked Example

```
Query: "Should I sell my TSLA position before earnings?"

Stage 1 — Exact Match
  normalize → "should i sell my tsla position before earnings"
  hash → lookup → not found
  → MISS, continue

Stage 2 — Routing Classifier
  Has ticker (TSLA) + action verb (sell) + temporal context (before earnings)
  Not real-time data, not a write/action operation
  → SEMANTIC_OK for this illustrative walkthrough

Stage 3 — Structure Extraction (incoming)
  { entities: [TSLA], polarity: SELL, temporal: "before earnings", negation: false }

Stage 4 — Vector Search
  Top-K candidates returned from index:

  Candidate A: "Should I buy TSLA before earnings?"
    cosine: 0.994, stored structure: { entities: [TSLA], polarity: BUY, temporal: "before earnings" }

  Candidate B: "When should I sell my TSLA position?"
    cosine: 0.861, stored structure: { entities: [TSLA], polarity: SELL, temporal: null }

Stage 5 — Facet Gates

  Candidate A:
    entities: {TSLA} == {TSLA}   ✓
    polarity: SELL != BUY        ✗  ← GATE FAILS
    → Hard CACHE_MISS, drop candidate

  Candidate B:
    entities: {TSLA} == {TSLA}   ✓
    polarity: SELL == SELL       ✓
    negation: false == false     ✓
    numerics: [] == []           ✓
    temporal: "before earnings" vs null  → compatible (candidate is more general)  ✓
    → All gates pass
    cosine 0.861 → gray zone → forward to judge

Stage 6 — LLM Judge
  Q1: "Should I sell my TSLA position before earnings?"
  Q2: "When should I sell my TSLA position?"
  Judge response: reuse=false
  ← Q1 asks WHETHER to sell; Q2 asks WHEN to sell — different answers required
  → CACHE_MISS

Result: LLM is called. If insertion policy permits, the response is stored with
its embedding, structured signature, identifier metadata, and query facets.
```

---

## Invariants

1. **A semantic `CACHE_HIT` requires every applicable safety check to pass.** A gate failure or negative judge verdict is a miss.
2. **`SKIP_CACHE` queries are never stored.** Real-time and personalized responses are not written to the cache.
3. **Cached structure is recorded at write time.** Structured signatures and facets are stored at index time, not recomputed from cached queries during lookup.
4. **The judge is a classifier, not a generator.** It never produces content, answers questions, or explains its reasoning.
5. **Gates are always applied before consulting cosine score for a hit/miss decision.** A cosine score in the clear-hit band does not bypass gates.

---

## Evaluation

Precision is the primary metric. The adversarial test suites are organized by failure mode — the same taxonomy used to design the gates:

| Trap type | What it tests | Typical cosine range |
|---|---|---|
| Polarity flip | Buy vs. sell, long vs. short, bullish vs. bearish | 0.97–0.99 |
| Entity swap | AAPL vs. TSLA, aspirin vs. ibuprofen | 0.93–0.96 |
| Negation | "is" vs. "is not", "with" vs. "without" | 0.96–0.98 |
| Numerical substitution | $10K vs. $1M, 5% vs. 50% | 0.94–0.99 |
| Temporal freshness | "today's price" vs. "typical price" | 0.92–0.96 |
| Subtype confusion | ETF vs. mutual fund, Roth vs. traditional IRA | 0.94–0.97 |

Domain suites: **Banking** (94 adversarial pairs), **Healthcare** (12 clinical pairs), **Personal Finance / Investment Banking** (32 adversarial pairs).

General-purpose benchmark: Quora Question Pairs (`is_duplicate` labels via Hugging Face `datasets`) for precision/recall measurement at scale.

---

## Open Questions

- **Threshold calibration.** The default 0.70/0.86 boundaries are global. Per-namespace calibration may improve hit rate without relaxing precision on sensitive workloads.
- **Extraction coverage.** Entity extraction uses pattern matching and tokenizer heuristics. A domain-adapted NER model would reduce gate misses from extraction failures.
- **TTL policy.** Queries with a non-null `temporal` field need TTL-based cache invalidation. A cached answer for "what's the Fed rate this quarter" should not persist indefinitely.
- **Multi-turn context.** The pipeline currently treats each query atomically. The same question can require a different answer depending on conversation state — this is not yet handled.
- **Gate calibration by route and namespace.** The current gates are conservative and mostly binary. Calibrated policies may recover recall while preserving must-not-reuse constraints.
