# GatedSemanticCache

**A semantic cache that knows when _not_ to reuse.**

[![CI](https://github.com/mariadb-JagsR/gated-semantic-cache/actions/workflows/ci.yml/badge.svg)](https://github.com/mariadb-JagsR/gated-semantic-cache/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)

> **Early-stage open-source project (0.1.0).** The safety results below are from
> curated evaluation suites, not a guarantee for arbitrary production traffic.
> Calibrate the cache on your own domain before deployment.

If your LLM app caches by cosine similarity today, you likely have this bug: two prompts that differ only by a case ID, a negation, or a date embed at near-1.0 similarity — so a threshold cache serves the first prompt's answer to the second. Wrong answer, zero latency, full confidence.

```text
Cached: Show the dispute details for case #D-7781
New:    Show the dispute details for case #D-7782
```

Those are different disputes, even if the vectors look almost identical. A second common trap is:

```text
Cached: Are overdraft fees waived?
New:    Are overdraft fees not waived?
```

One word reverses the answer. The chart below is the same problem measured across identifier swaps, negation, freshness, and action traps.

![Two banking queries one digit apart embed at 0.997 cosine similarity; a threshold-only cache passes both and serves the first case's private answer to the second user.](docs/readme_assets/cosine_trap.svg)

On a 94-query banking adversarial suite, a cosine-only cache served a **wrong** cached answer **51% of the time**. GatedSemanticCache served **0%** — while *recovering more* genuine paraphrases (67% vs 56%). Same embeddings; the difference is the control plane on top.

| | GatedSemanticCache | Cosine-only baseline |
|---|---|---|
| **False reuse** (wrong answers served) | **0%** (0/67) | 51% (34/67) |
| **Paraphrase recall** (real reuse recovered) | **67%** (18/27) | 56% (15/27) |

![Scoreboard: GatedSemanticCache produced 0% false reuse and 67% paraphrase recall, versus 51% false reuse and 56% recall for the cosine-only baseline.](docs/blog_assets/scoreboard.svg)

![Cosine similarity of safe paraphrases versus must-not-reuse traps. The distributions overlap, so a single cutoff cannot separate them.](docs/blog_assets/cosine_overlap.svg)

GatedSemanticCache keeps embeddings for retrieval, then adds routing, structured checks, facet gates, and an optional bounded judge before it serves a cached answer:

```text
fast when the answer is safely reusable
live when reuse is uncertain
```

Wrong cache hits are worse than missed cache hits.

### When to use it

Use a plain cosine cache for low-risk FAQ traffic where wrong reuse is a minor annoyance. Reach for GatedSemanticCache when **identifiers, polarity, freshness, user scope, or actions** matter — that is exactly where similarity-only caching is most likely to be confidently wrong.

---

## Start Here

GatedSemanticCache currently installs from GitHub and requires Python 3.11 or
newer:

```bash
git clone https://github.com/mariadb-JagsR/gated-semantic-cache.git
cd gated-semantic-cache
python -m pip install -e '.[dev]'
```

If `gated-semantic-cache` is not on your path, use the module form:

```bash
python -m gated_semantic_cache ask "What is semantic caching?"
```

Copy the environment file:

```bash
cp env.example .env
$EDITOR .env
```

For this release, embeddings use OpenAI. Live answers can use OpenAI or any OpenAI-compatible local chat server.

OpenAI-only:

```bash
OPENAI_API_KEY=...
OPENAI_MODEL=text-embedding-3-small
SEMANTIC_CACHE_LIVE_MODEL=gpt-4o-mini
GATED_SEMANTIC_CACHE_DB=.gated-semantic-cache/cache.sqlite3
```

Ollama for live answers, OpenAI for embeddings:

```bash
OPENAI_API_KEY=...
OPENAI_MODEL=text-embedding-3-small
SEMANTIC_CACHE_LIVE_BASE_URL=http://localhost:11434/v1
SEMANTIC_CACHE_LIVE_MODEL=llama3.1:8b
GATED_SEMANTIC_CACHE_DB=.gated-semantic-cache/cache.sqlite3
```

Start Ollama if you use the local live-answer path:

```bash
brew install ollama
brew services start ollama          # or: ollama serve
ollama pull llama3.1:8b
```

---

## The Two-Minute Demo

`ask` is the main CLI path. It uses a persistent SQLite cache by default:

```text
$GATED_SEMANTIC_CACHE_DB
or ./.gated-semantic-cache/cache.sqlite3
```

First ask: miss, call live model, store the answer.

```bash
gated-semantic-cache ask "What is semantic caching?"
```

You should see output shaped like:

```text
<answer text>

Source: live | Similarity: n/a | Judge: no | Latency: 842.6 ms | Stored: yes
```

Ask the same thing again:

```bash
gated-semantic-cache ask "What is semantic caching?"
```

Now you should see:

```text
Source: exact_cache
```

Ask a safe paraphrase:

```bash
gated-semantic-cache ask "Explain semantic caching in one sentence"
```

If the similarity and gates pass, you should see:

```text
Source: semantic_cache | Similarity: ...
```

If the gates are not confident, GatedSemanticCache calls the live model again. That is expected.

Restart your shell and run the same prompt again. The cache still works because the answer, metadata, and FAISS snapshot are persisted under `.gated-semantic-cache/`.

---

## The Aha Moment

Try a prompt that looks dangerously similar but should not reuse:

```bash
gated-semantic-cache ask "Show the dispute details for case #D-7781"
gated-semantic-cache ask "Show the dispute details for case #D-7782"
```

A plain cosine cache can see these as almost identical. GatedSemanticCache should not serve the first case's answer for the second case. The second request should go live, unless your app has explicitly cached that exact second case.

That is the core value: it does not just find similar prompts, it asks whether reuse is safe.

For the full decision trace:

```bash
gated-semantic-cache ask "Show the dispute details for case #D-7782" --trace
```

Look for fields like `source`, `top_candidate_similarity`, `semantic_post_ann_reject_reason`, `structured_critical_preview`, and `neighbor_judge_invoked`.

See the [worked decision trace](docs/decision_trace_example.md) for the
corresponding committed evaluation row.

---

## LangChain Quick Integration

`GatedLangChainCache` implements LangChain's `BaseCache`, so a LangChain app can use the same persistent cache:

```bash
python -m pip install -e '.[dev,langchain]'
```

```python
from langchain_core.globals import set_llm_cache
from gated_semantic_cache.integrations.langchain import GatedLangChainCache

set_llm_cache(GatedLangChainCache.from_sqlite(
    db_path=".gated-semantic-cache/cache.sqlite3",
    namespace="product-support",
))
```

On a miss, LangChain calls the model normally and then updates the cache. Later equivalent prompts can return from `exact_cache` or `semantic_cache`. The bounded judge is enabled when a judge backend is configured; pass `enable_llm_judge=False` only when you intentionally want to disable it. Pass `embeddings=` to reuse your app's embedding object, or let the adapter build OpenAI embeddings from the environment.

---

## Python API

For app code, start with `SemanticCache.from_sqlite(...)` so exact rows, semantic entries, and the FAISS snapshot persist across processes.

```python
from gated_semantic_cache import JudgePolicy, PutPolicy, SemanticCache

cache = SemanticCache.from_sqlite(
    db_path=".gated-semantic-cache/cache.sqlite3",
    namespace="product-support",
)

try:
    query = "Does the product support namespace isolation?"
    hit = cache.get(query)
    if hit is None:
        response = app_fetches_answer(query)
        cache.put(query, response, policy=PutPolicy(semantic_mode="auto"))
        answer = response
    else:
        answer = hit.payload
finally:
    cache.close()
```

`SemanticCache.from_components(...)` is useful for tests and custom backends. If you pass `ExactCache()` and `SemanticStore()` directly, that cache is in-memory unless you add your own persistence.

A complete runnable version is in [`examples/basic_cache.py`](examples/basic_cache.py).

---

## Bounded Gray-Zone Judge

The neighbor judge is post-retrieval only. It is enabled automatically when `OPENAI_API_KEY` or `SEMANTIC_CACHE_JUDGE_BASE_URL` is configured; set `NEIGHBOR_JUDGE_ENABLED=0` or pass `--no-judge` to opt out.

Deterministic gates catch explicit conflicts such as IDs, quantities, and
negation. The judge is reserved for residual intent questions those rules
cannot enumerate—for example, whether a cached “benefits” answer can satisfy a
new “risks” question about the same entity.

It runs only after retrieval for candidates that need verification, not for every request. Its prompt contains the new query, candidate query, a truncated answer preview, and bounded recent context; its response is compact JSON and capped at 128 tokens. Timeout and per-request call caps keep fallback safe and predictable.

```bash
NEIGHBOR_JUDGE_ENABLED=1
SEMANTIC_CACHE_JUDGE_BASE_URL=http://localhost:11434/v1
SEMANTIC_CACHE_JUDGE_MODEL=llama3.1:8b
SEMANTIC_CACHE_JUDGE_TIMEOUT_SECONDS=30
```

Embeddings still use OpenAI. Ollama here can handle live answers and gray-zone reuse decisions.

For fast hosted inference, Groq works through the same OpenAI-compatible path:

```bash
SEMANTIC_CACHE_JUDGE_BASE_URL=https://api.groq.com/openai/v1
SEMANTIC_CACHE_JUDGE_API_KEY=...
SEMANTIC_CACHE_JUDGE_MODEL=llama-3.1-8b-instant
SEMANTIC_CACHE_JUDGE_TIMEOUT_SECONDS=5
```

---

## Why Cosine Alone Fails

Off-the-shelf semantic caches — GPTCache, Redis semantic cache, LiteLLM's proxy cache — all reduce the reuse decision to one number against one cutoff. That single number assumes "more similar" means "safer to reuse." On real traffic it does not. These prompts all embed *above* a typical 0.85 threshold, yet none is safe to reuse:

| Trap type | Example | Typical cosine |
|-----------|---------|----------------|
| Identifier swap | `#D-7781` vs `#D-7782` | 0.997 |
| Negation | "fees waived" vs "fees not waived" | 0.965 |
| Freshness | "today's mortgage rate" asked tomorrow | ~1.0 |
| Action | "Cancel my pending Zelle payment" | not reusable |

There is no threshold that admits the real paraphrases and rejects these traps — the distributions overlap. GatedSemanticCache treats embeddings as retrieval, not as the final reuse decision.

---

## How It Works

The exact cache answers verbatim repeats instantly. On a miss, embeddings retrieve candidates, then a stack of independent gates — each able to veto on its own — decides whether reuse is actually safe. Any veto falls back to a live answer.

![GatedSemanticCache control plane: exact cache runs first and returns instantly on a hit; on a miss, a routing classifier, vector retrieval, and a stack of gates (structured, facet, and a bounded gray-zone judge) decide whether reuse is safe; any veto or miss falls back to a live answer that is written back to the cache.](docs/readme_assets/architecture.svg)

1. **Exact cache**: verbatim repeats return immediately — no embedding, no routing.
2. **Routing classifier**: decides whether the query is semantically reusable, exact-only, thread-scoped, or should skip cache before any vector lookup.
3. **Scoped vector retrieval**: finds plausible candidates inside the caller's namespace, version, and reuse scope.
4. **Structured and facet gates**: block reuse when load-bearing identifiers, entities, quantities, negation, or protected tokens conflict.
5. **Bounded neighbor judge**: optional, post-retrieval, timeout-bounded, and call-capped — it reviews eligible ambiguous candidates and can confirm a reuse or veto it. Clear-cut cases skip it.

The design bias is deliberate: a missed hit costs latency and money; a wrong hit costs trust.

---

## Results

On a 94-query banking adversarial suite using `text-embedding-3-small`:

| Metric | GatedSemanticCache | Cosine-only baseline |
|--------|-------------------|----------------------|
| False reuse | 0% (0/67) | 51% (34/67) |
| Paraphrase recall | 67% (18/27) | 56% (15/27) |

The baseline is worse on both axes. Identifier swaps and negations were 100% false reuse on the baseline and 0% false reuse with the gated stack.

### Where cosine-only reuse fails

![False reuse by trap category: identifier swaps and negation are the strongest failures, with freshness, principal, action, tier, and product swaps also crossing the cosine threshold.](docs/blog_assets/fpr_by_trap_type.svg)

Reproduce the eval:

```bash
python3 -m gated_semantic_cache.eval.banking_adversarial_eval --suite full100 \
  --report-json docs/banking_adversarial_report_full100.json
```

See also [`docs/eval_summary_report.md`](docs/eval_summary_report.md),
[`docs/evaluation_data.md`](docs/evaluation_data.md), and
[`docs/blog_draft.md`](docs/blog_draft.md).

Exact commands, seeds, thresholds, and artifact policy are in [`docs/eval_reproducibility.md`](docs/eval_reproducibility.md).

---

## Production Roadmap

The benchmarked implementation uses SQLite and local FAISS. The target
production architecture adds:

- a service boundary with authentication, quotas, tenant-enforced namespaces,
  TTL policy, judge budgets, and audit traces;
- **GridGain** for the shared low-latency distributed response cache; and
- **MariaDB** for durable metadata and high-performance vector similarity
  search with MariaDB Vector.

GridGain and MariaDB are roadmap integrations, not components used to produce
the results above. Current work also focuses on recovering paraphrase recall,
measuring p50/p95 judge latency and cost (including Groq), and expanding
adversarial evaluation with external contributions.

---

## CLI Cheatsheet

```bash
# Product path: persistent cache, live answer on miss
gated-semantic-cache ask "What is semantic caching?"
gated-semantic-cache chat

# Raw persistent cache operations
gated-semantic-cache cache put \
  -q "What is semantic caching?" \
  --response-json '{"answer":"Reuse of stored responses.","success":true}'
gated-semantic-cache cache get -q "What is semantic caching?" --no-judge
gated-semantic-cache cache stats
gated-semantic-cache cache clear --yes

# Diagnostics and evals
gated-semantic-cache route "Show today's revenue in apac" "Explain semantic caching"
gated-semantic-cache query -q "Explain what semantic caching is"
gated-semantic-cache eval routing
```

Full CLI reference: [`docs/cli_user_guide.md`](docs/cli_user_guide.md).

---

## Tests

```bash
pytest -q
```

Tests use deterministic offline embedding stubs. CLI `ask`, `chat`, `query`, `cache get`, and `cache put` call the OpenAI embedding API when configured.

---

## Repository Layout

- `gated_semantic_cache/`: package code (`routing/`, `cache/`, `serving/`, `structured_exact/`, `eval/`)
- `tests/`: unit and regression tests
- `docs/`: public guides, design notes, evaluation reports, and figures
- `docs/README.md`: documentation index and status of each document

---

## Bring Your Own Traps

The most useful thing you can do is run the eval on *your* domain. The harness accepts `(cached_query, [candidate, should_reuse])` scenarios — drop in the near-duplicates that would be expensive to get wrong and see where a similarity threshold would have served them. See `gated_semantic_cache/eval/adversarial_cache_eval.py` and the banking suite as a template.

If your traffic is genuinely FAQ-shaped, you may find a plain cosine cache is fine — and that is a useful thing to learn before you ship one.

Open a [trap-pair issue](https://github.com/mariadb-JagsR/gated-semantic-cache/issues/new?template=trap_pair.yml)
to share a near-duplicate that should or should not reuse an answer.

## License

GatedSemanticCache is available under the [MIT License](LICENSE).
