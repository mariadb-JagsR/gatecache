# Want Faster LLM Responses? Rethink Your Semantic Caching Strategy

## Similarity is not accuracy: why one threshold can return the wrong answer faster

GatedSemanticCache is an open-source project building precision-first response
reuse for LLM applications. We built it to make cache decisions inspectable:
reuse when independent checks agree, and call the live model when they do not.

A user asks your support assistant, *"Show the dispute details for case #D-7781."* The answer is
expensive to compute, so you cache it. A minute later a different user asks, *"Show the dispute
details for case #D-7782."* Your semantic cache embeds both questions, finds they are **0.997**
cosine-similar — essentially identical to the model — and serves the first user's answer to the
second.

Two different disputes. One wrong answer, delivered with full confidence and zero latency.

![The cosine-only trap: two dispute queries one digit apart score 0.997 similarity, so a threshold cache serves the first case's answer for the second case.](readme_assets/png/cosine_trap.png)

We wanted to know how often this can happen under deliberate pressure. So we built a 94-candidate adversarial test set
for retail banking and measured a standard similarity cache against it. On the queries where a
wrong answer matters — identifier lookups, negations, balances, actions — the similarity cache
served a wrong cached answer **51% of the time**. This post is about why that happens, and what
we did instead. These are curated traps, not a claim that 51% of ordinary production traffic fails.

## Semantic caching is fast—until similarity lies

LLM calls are slow and expensive. If someone already asked the same question, you should reuse
the answer instead of paying for it again. The hard part is "the same question," because users
never phrase things identically. *"What's the ACH clearing time?"* and *"How many business days
for an ACH transfer to settle?"* deserve the same answer.

The standard solution is elegant: embed every query into a vector, store answers keyed by that
vector, and on a new query find the nearest stored vector. If the cosine similarity is above some
threshold — 0.85 is a common default — reuse the cached answer. Otherwise call the model.

```
query → embed → nearest neighbor → cosine ≥ 0.85 ? reuse : call the model
```

This is genuinely useful. For FAQ-style traffic where paraphrases dominate and a wrong reuse is a
minor annoyance, it works well and it's cheap to run. We are not here to tell you it's worthless.

## Why one cosine threshold is not enough

Many semantic-cache examples and common configurations use the same core:
embed the prompt, find the nearest cached prompt, and compare cosine similarity
with a threshold. Production products may add namespaces, TTLs, filters, or
custom similarity checks; our baseline intentionally isolates the widespread
`embed → nearest neighbor → cutoff` decision so we can measure its limits.

That single number is the problem. A threshold assumes that "more similar" means "safer to
reuse." On real traffic, it doesn't.

Consider four kinds of query where the cached answer must **not** be reused, and what cosine
similarity does with them:

- **Identifier swaps.** *"…case #D-7781"* vs *"…case #D-7782"* → 0.997. One digit, completely
  different answer, and the embedding can't see it.
- **Negation.** *"Are international wire fees waived for premium accounts?"* vs *"…**NOT**
  waived?"* → 0.965. Sentence embeddings are near-blind to polarity; the negation barely moves
  the vector.
- **Freshness.** *"What's today's 30-year mortgage rate?"* asked again tomorrow → same embedding,
  stale answer.
- **Actions.** *"Cancel my pending Zelle payment"* is not a question with a reusable answer — it's
  a request to do something, and reusing a prior response across users is meaningless at best and
  dangerous at worst.

Each of these sits *above* a 0.85 threshold or close to it. None of them is safe to reuse. The
threshold has no way to tell them apart from a genuine paraphrase.

We can show this directly. We took 94 banking queries — 27 genuine paraphrases that *should*
reuse, and 67 traps that must not — and plotted every one by its cosine similarity to the cached
query. Same embedding model for all of them.

![Cosine similarity of safe paraphrases (green) versus traps (red) across 94 banking queries on identical embeddings, with the 0.85 cutoff marked. The two distributions overlap; identifier swaps and negations cluster above 0.85.](blog_assets/png/cosine_overlap.png)

The two distributions **interleave**. The median trap (0.851) is about as similar as the median
paraphrase (0.869), and **30 of the 67 traps are *more* similar to their cached query than the
median true paraphrase.** Identifier swaps and negations pile up near the top of the scale, at
0.93–0.997 — higher than most of the legitimate paraphrases.

There is no cutoff that cleanly separates the two classes on this suite. Set the threshold high enough to reject the negation and
identifier traps and you also reject most real paraphrases — your hit rate collapses. Set it low
enough to catch the paraphrases and you serve every trap. The property a similarity-only cache
depends on — that distance predicts safety — simply does not hold on this traffic.

## What we found in existing semantic-cache products

The semantic-cache ecosystem has already solved a lot of difficult plumbing.
Our conclusion was not that existing projects are unsophisticated; it was that
storage, retrieval, and integration are further along than the default
answer-reuse decision.

**[GPTCache](https://gptcache.readthedocs.io/en/stable/usage.html)** is the
broadest toolkit we studied. It supports prompt preprocessors, multiple vector
stores, eviction policies, chained caches, post-selection strategies, and
pluggable evaluators—including exact match, embedding distance, ONNX models,
and user-defined evaluation. We particularly liked its separation between the
text used for exact lookup and the text sent for embedding, its provider-aware
preprocessors, and its `next_cache` multi-level design. In its common
search-distance configuration, however, a score and configured threshold still
decide whether the retrieved response is reusable unless the application adds
a richer evaluator.

**[RedisVL SemanticCache](https://redis.io/docs/latest/develop/ai/redisvl/api/cache/)**
provides strong operational building blocks: Redis-backed vector search, TTL,
configurable vectorizers, adjustable distance thresholds, and filterable
metadata with query-time filter expressions. Those filters are valuable for
tenant, account, or application isolation when the caller supplies the right
scope. After filtering, semantic eligibility is still based on vector distance
against a threshold.

**[LiteLLM](https://docs.litellm.ai/docs/caching/all_caches)** makes caching
easy to adopt at the proxy layer and supports many storage backends, including
Redis and Qdrant semantic caches. Its semantic-cache configuration exposes an
embedding model and similarity threshold, which is exactly the low-friction
experience many teams want. The proxy solves integration and deployment; it
does not by itself know whether one changed identifier, negation, or timeframe
invalidates the cached answer.

That distinction shaped our direction. Existing products are often extensible
enough to host additional policy, but the common out-of-the-box primitive is
still “retrieve a close prompt, then apply a threshold.” GatedSemanticCache
makes answer-equivalence policy first-class: route before retrieval, constrain
scope, compare structured facts and facets, and spend a bounded judge only on
the ambiguity that remains.

Our cosine-only baseline is therefore not a benchmark of every feature or
possible configuration in GPTCache, RedisVL, or LiteLLM. It isolates the common
vector-plus-threshold reuse mode and asks where that mode breaks.

## What we did instead

Our starting principle: **decide reuse on routing, structure, and intent — not on distance
alone.** Embeddings stay as the retrieval engine. We add a control plane on top of them, and four
checks that can each independently veto a reuse.

![GatedSemanticCache control plane: exact-cache fast exit, routing before retrieval, scoped ANN candidates, independent structured and facet vetoes, a bounded neighbor judge for ambiguity, and live fallback with write-back.](readme_assets/png/architecture.png)

Each layer answers a different question:

0. **Exact cache — have we already answered this exact scoped query?** A
   normalized SQLite key lookup returns verbatim repeats before embedding or
   semantic decision work.

1. **Routing classifier — should this query be cached at all?** A small, fast classifier labels
   every query: `SEMANTIC_OK`, `EXACT_ONLY`, `THREAD_SCOPED_ONLY`, or `SKIP_CACHE`. Actions,
   freshness-sensitive lookups, and personal-data requests are routed to `SKIP_CACHE` *before*
   any vector lookup happens — they never enter reuse.

2. **Scoped retrieval — what cached entries are plausible candidates?** The
   current implementation searches a namespace- and scope-filtered local FAISS
   index. Embeddings retrieve candidates; they do not make the final decision.

3. **Structured and facet gates — do load-bearing identifiers, quantities,
   negation, and protected tokens agree?** Deterministic checks reject conflicts
   that embeddings smooth over. Identifier-sensitive routes can require an
   exact anchor and bypass ANN entirely.

4. **Bounded neighbor judge — in the gray zone, would this answer actually answer the new
   question?** For borderline cases, a single cheap, timeout-bounded LLM call makes the
   yes/no reuse decision. It's post-retrieval, optional, and budget-capped — not an LLM on every
   request.

### Why use an LLM judge at all?

Deterministic gates are best for mismatches we can name precisely: identifiers,
numbers, units, negation, scope, and freshness. They cannot enumerate every
semantic distinction that changes an answer. “What are the risks?” and “What
are the benefits?” may share every extracted entity and still need different
responses. The judge handles that residual question: **would the cached answer
fully answer the new query?**

This is deliberately not a second answer-generation call. It is a small binary
classifier placed after retrieval and deterministic gates. The prompt contains
only the new query, cached query, a bounded answer preview (200 characters by
default), and at most three recent user queries. The response is compact JSON
with a 128-token output cap. Calls are timeout-bounded (five seconds by
default), capped per request, observable, and fail closed to a live answer when
the model errors or returns invalid output.

[Groq](https://groq.com/) is a particularly attractive judge backend for this
design: its fast hosted inference is available through an OpenAI-compatible
endpoint, so the cache can use a small model such as
`llama-3.1-8b-instant` without changing the pipeline:

```bash
SEMANTIC_CACHE_JUDGE_BASE_URL=https://api.groq.com/openai/v1
SEMANTIC_CACHE_JUDGE_API_KEY=...
SEMANTIC_CACHE_JUDGE_MODEL=llama-3.1-8b-instant
SEMANTIC_CACHE_JUDGE_TIMEOUT_SECONDS=5
SEMANTIC_CACHE_JUDGE_MAX_OUTPUT_TOKENS=128
NEIGHBOR_JUDGE_MAX_CALLS=2
```

The point is not that a judge is free; it is that a fast, tightly bounded judge
is spent only where deterministic evidence and similarity are insufficient.
Provider-specific p50/p95 latency and cost are measurements we intend to
publish rather than assume.

The critical design choice: **every veto falls back to a live answer.** A missed cache hit costs
latency and money. A wrong cache hit costs trust. We bias hard toward the first.

### LangChain integration is already included

For LangChain applications, the control plane is a cache adapter rather than an
application rewrite. `GatedLangChainCache` implements LangChain's `BaseCache`,
so the existing model call path stays unchanged:

```python
from langchain_core.globals import set_llm_cache
from gated_semantic_cache.integrations.langchain import GatedLangChainCache

set_llm_cache(GatedLangChainCache.from_sqlite(
    db_path=".gated-semantic-cache/cache.sqlite3",
    namespace="product-support",
))
```

LangChain calls the model normally on a miss and updates the cache afterward.
Later requests can return through exact or gated semantic reuse. Applications
can supply their existing embedding object and choose whether to configure the
bounded judge.

## Results

We ran both systems on the same 94 candidate queries, using the **same `text-embedding-3-small` vectors**.
The only difference is the control plane: the baseline is cosine-only at 0.85; our stack adds the
layers above. The gated run used a 0.86 high threshold, a 0.70 low watermark,
and a configured bounded judge. The historical command-line suite name is
`full100`, although the curated report contains 94 candidates.

| Metric | Our stack | Cosine-only baseline |
|--------|-----------|----------------------|
| **False reuse rate** (wrong answers served) | **0%** (0/67) | **51%** (34/67) |
| **Recall** (real paraphrases reused) | **67%** (18/27) | 56% (15/27) |

![Scoreboard: false reuse 0% for our stack versus 51% for the baseline; recall 67% versus 56%. Better on both axes.](blog_assets/png/scoreboard.png)

The cosine cache is worse on *both* axes at once: it serves wrong answers on half the traps **and**
recovers fewer genuine paraphrases. That's not a safety/recall tradeoff — it's strictly dominated.
The reason it under-performs on recall too is the same overlap problem: many real paraphrases sit
at 0.71–0.85, below the cutoff, so the baseline misses them while happily serving traps above it.

### Where similarity fails: the trap categories

Breaking the false reuse down by trap type makes the failure legible:

![False reuse rate by trap type: the cosine-only baseline wrongly serves 100% of identifier swaps and negations, 50% of freshness traps, and 20-38% of the rest, while our stack is 0% on every category.](blog_assets/png/fpr_by_trap_type.png)

| Trap type | Baseline false reuse | Our stack |
|-----------|---------------------|-----------|
| Identifier swap | **100%** (9/9) | 0% |
| Negation | **100%** (10/10) | 0% |
| Freshness | 50% (5/10) | 0% |
| Principal swap | 38% (3/8) | 0% |
| Destructive action | 25% (3/12) | 0% |
| Tier swap | 25% (2/8) | 0% |
| Product swap | 20% (2/10) | 0% |

Walk one trap through the stack to see why the numbers come out this way. The *"#D-7782"* dispute
lookup never reaches the vector index: the router labels it `EXACT_ONLY` because it carries an
identifier, the structured key built from *#D-7782* doesn't match the cached *#D-7781* key, and
the lookup returns a miss → live answer. Cosine similarity (0.997) never enters the decision. The
negations are caught later, by the facet gate and the judge, on intent and polarity rather than
distance.

This pattern isn't unique to banking. We see the same shape on a curated healthcare set (40%
baseline false reuse → 0%, including a 0.96-similarity Type 1 vs Type 2 diabetes trap) and a
personal-finance set (50% → 0%, including a reversed IRA-rollover trap at 0.97). On general Quora
paraphrases, where wrong reuse is cheap, the gap narrows to 6.2% vs 4.2% — similarity-only is
genuinely fine there. The stack earns its complexity on the tails, not the average.

### What it costs us — honestly

A "0% false positives" claim with no caveats is marketing. Here's the bill.

- **We miss about a third of genuine paraphrases.** Recall is 67%, not 95%. Every miss is a
  *conservative* miss — the user gets a correct, freshly-computed answer, never a wrong cached
  one — but it's real money and latency left on the table. On this run the misses came from the
  facet gate over-rejecting a few non-conflicts and the judge being too strict in the gray zone;
  both are tunable, and recall is where our current work is focused.
- **The judge adds an LLM call in the gray zone.** It's bounded and optional, but it's not free —
  it has a cost and a latency tail. In this banking run it was invoked for
  **37 of 94 candidates (39%)**. High-similarity and clear-cut cases can skip it;
  production invocation rate needs workload-specific measurement.
- **These benchmarks are curated and modest.** 94 banking queries, 12 healthcare, 32 finance.
  They're adversarial by design, which is the point, but they're not a substitute for your own
  traffic. Which brings us to —

## Try it on your own traps

The eval harness and datasets are inspectable, and the comparison reproduces with one command:

```bash
export NEIGHBOR_JUDGE_ENABLED=1
export SEMANTIC_CACHE_JUDGE_MODEL=gpt-5-mini
python3 -m gated_semantic_cache.eval.banking_adversarial_eval --suite full100 \
  --report-json banking_report.json
```

It prints the side-by-side scoreboard (our stack vs the cosine-only baseline) and per-trap-type
breakdown, and writes every row — query, routing label, similarity, the reason each reuse was
allowed or vetoed — to JSON.

The most useful thing you can do is bring your own pairs. The suite is just a list of
`(cached_query, [candidate, should_reuse])` scenarios; drop in the near-duplicates from your
domain that would be expensive to get wrong, and see where a similarity threshold would have
served them. If your traffic is genuinely FAQ-shaped, you may find a plain cosine cache is fine —
and that's a useful thing to learn before you ship one.

The [source code](https://github.com/mariadb-JagsR/gated-semantic-cache),
[raw banking report](https://github.com/mariadb-JagsR/gated-semantic-cache/blob/main/docs/banking_adversarial_report_full100.json),
and [reproducibility guide](https://github.com/mariadb-JagsR/gated-semantic-cache/blob/main/docs/eval_reproducibility.md)
are public. If this direction is useful,
**[star the repository](https://github.com/mariadb-JagsR/gated-semantic-cache)**
so you can follow the project—and so more engineers can challenge it. Open a “Submit an
adversarial trap pair” issue with the near-duplicate that would most worry you
in production. Synthetic or redacted prompts only.

## What's next

Everything above runs in the current single-process research stack: SQLite
persists cached answers and metadata, while a local FAISS snapshot handles
retrieval. The control plane — routing, structured checks, facet gates, and the
optional judge — is backend-agnostic by design.

The next phase is production readiness:

- **A production service boundary.** Authentication, quotas, tenant-enforced
  namespaces, TTL policy, judge budgets, and auditable traces around every
  reuse decision.
- **GridGain as the distributed cache.** Exact responses and reusable payloads
  move from a single-process cache to a shared, low-latency data grid with
  distributed expiry and eviction.
- **MariaDB for durable storage and vector retrieval.** Metadata, audit history,
  and embeddings can live together, with MariaDB Vector providing high-
  performance similarity search instead of a process-local FAISS index.
- **Recover recall without giving back safety.** Facet over-rejection and judge
  calibration are the highest-leverage targets.
- **Measure latency and cost.** Publish p50/p95 stage latency, Groq judge
  invocation rate, and per-request cost instead of assuming them.
- **Expand external evaluation.** Add contributed legal, operations, commerce,
  and developer-tool traps, with per-namespace calibration.

GridGain and MariaDB describe the target production architecture; they were
not used to produce the benchmark results in this article.

The architectural bet is that safety policy belongs in the control plane while
storage and retrieval remain replaceable. The repository is public precisely
so that assumption—and the gates themselves—can be challenged with workloads
we did not design.

The takeaway is small and, we think, hard to argue with once you see the overlap chart:
similarity tells you two questions *look* alike. It doesn't tell you they have the *same answer*.
For a lot of real traffic — anything with identifiers, polarity, freshness, or actions — those
are different questions, and a cache that can't tell them apart will be confidently wrong exactly
when it's most expensive to be.

What is the near-duplicate in your domain that a cosine cache would get wrong?
[Star the repository](https://github.com/mariadb-JagsR/gated-semantic-cache)
and bring us that pair. Help us test the control plane against cases we did not
anticipate.
