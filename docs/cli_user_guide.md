# `gated-semantic-cache` CLI user guide

Install and invoke:

```bash
python -m pip install -e '.[dev]'
gated-semantic-cache --version
gated-semantic-cache --help
python -m gated_semantic_cache --help   # equivalent
```

Optional env files are loaded automatically (if `python-dotenv` is installed): repo-root `.env` then `./.env` (cwd wins).

---

## Commands that require `OPENAI_API_KEY`

These embed text with OpenAI (`text-embedding-3-*` by default). Set `OPENAI_API_KEY` or pass `--openai-api-key` once:

| Command | Purpose |
|--------|---------|
| `ask` | Product path: persistent lookup, live LLM on miss, durable put, user-oriented output |
| `chat` | Interactive persistent `ask` loop |
| `query` | Diagnostic full pipeline: in-memory routing → exact → semantic ANN; JSON trace + latency |
| `repl` | Diagnostic interactive loop in **one process** |
| `cache get` | Lookup against **SQLite + hydrated FAISS** (`SemanticCache.get`) |
| `cache put` | Insert/update durable rows + refresh FAISS snapshot (`SemanticCache.put`) |
| `cache repl` | Interactive lookups against the persistent cache |

Commands **without** this requirement include `route`, `eval …`, `cache stats`, and `cache clear`.

---

## `ask` — persistent first-run path

`ask` is the recommended CLI starting point. It uses `GATED_SEMANTIC_CACHE_DB` or `./.gated-semantic-cache/cache.sqlite3`, checks exact and semantic cache entries, calls a live chat model on miss, stores the answer, and prints a concise user-facing result.

```bash
gated-semantic-cache ask "What is semantic caching?"
gated-semantic-cache ask "What is semantic caching?"          # exact_cache
gated-semantic-cache ask "Explain semantic caching briefly"   # semantic_cache when gates pass
```

Default output includes the answer plus `Source`, `Similarity`, `Judge`, `Latency`, and whether a live miss was stored. Use `--json` for machine-readable output without the full trace, or `--trace` for advanced debugging.

Live answers use OpenAI-compatible chat:

```bash
# OpenAI live answers
SEMANTIC_CACHE_LIVE_MODEL=gpt-4o-mini

# Ollama live answers; embeddings still use OpenAI
SEMANTIC_CACHE_LIVE_BASE_URL=http://localhost:11434/v1
SEMANTIC_CACHE_LIVE_MODEL=llama3.1:8b
```

Notable flags:

| Flag | Meaning |
|------|---------|
| `--db` | SQLite path (default `$GATED_SEMANTIC_CACHE_DB` or `.gated-semantic-cache/cache.sqlite3`) |
| `--live-model`, `--live-base-url`, `--live-api-key` | OpenAI-compatible chat backend for cache misses |
| `--stub-live` | Explicit debug/test mode that stores `live:{query}` instead of calling a model |
| `--json` | Print compact JSON |
| `--trace` | Print JSON including raw routing/retrieval trace |
| `--semantic-threshold` | Cosine floor for semantic reuse (default env or `0.86`) |
| `--no-judge` | Disable neighbor-judge policy for this run |

## `chat` — persistent interactive ask loop

```bash
gated-semantic-cache chat
```

`chat` is the same get-live-put flow as `ask`, kept open in one process. Empty line, `quit`, `exit`, or Ctrl-D exits.

---

## `query` — diagnostic in-memory pipeline

Runs the production embedding path in memory and returns JSON with `source`, `trace`, `payload_preview`, `total_latency_ms`. Use `ask` for the durable product flow.

```bash
gated-semantic-cache query -q "Explain semantic caching"
gated-semantic-cache query -f queries.txt -o out.json
gated-semantic-cache query -q "same text twice"   # second query can hit exact cache (same process)
```

Notable flags:

| Flag | Meaning |
|------|---------|
| `-q` / `--query` | Single message |
| `-f` / `--queries-file` | One query per line; `#` starts a comment |
| `--stateless` | New empty pipeline **per query** (no cross-query cache hits) |
| `--namespace` | Logical tenant (default `default`) |
| `--cache-namespace` | Override partition for cache keys (defaults to `--namespace`) |
| `--reuse-scope`, `--thread-scope` | Reuse / thread isolation metadata |
| `--semantic-threshold` | Cosine floor for semantic reuse (default env `SEMANTIC_THRESHOLD` or `0.86`) |
| `--neighbor-judge-*` | Gray-zone judge bands (see env fallbacks below) |
| `--semantic-ok-min-route-confidence` | Downgrade weak `SEMANTIC_OK` routes |
| `--openai-model` | Default `$OPENAI_MODEL` or `text-embedding-3-small` |
| `--openai-dimensions` | Reduced width for `text-embedding-3-*` (must match index dimension) |
| `--embed-cache` | LRU cache duplicate embedding strings in-process |
| `-o` / `--output-json` | Write JSON to file |
| `--no-pretty` | Single-line JSON |

---

## `repl` — interactive (in-memory pipeline)

One pipeline per process so you can type the **same** query twice and observe `exact_cache_hit` / semantic behavior.

```bash
gated-semantic-cache repl
```

Supports the same embedding and threshold knobs as `query` (see `--help`). Empty line, `quit`, `exit`, or Ctrl-D exits.

### Real LLM answers (`--live-llm`)

By default, diagnostic `query` / `repl` misses return a stub payload `live:{query}`. The neighbor judge only sees that echo in `Answer preview`, which weakens gray-zone decisions.

Use `--live-llm` to call a chat model on miss, store the real answer, and give the judge meaningful context on paraphrase probes:

```bash
gated-semantic-cache repl --live-llm
gated-semantic-cache repl --live-llm --live-model gpt-4o-mini
# Local Ollama for answers (embeddings still use OpenAI):
gated-semantic-cache repl --live-llm --live-base-url http://localhost:11434/v1 --live-model llama3.1:8b
```

| Flag / env | Meaning |
|------------|---------|
| `--live-llm` | Enable chat model on cache miss |
| `--live-model` / `SEMANTIC_CACHE_LIVE_MODEL` | Chat model (default `gpt-4o-mini`) |
| `--live-base-url` / `SEMANTIC_CACHE_LIVE_BASE_URL` | OpenAI-compatible server (optional) |
| `OPENAI_API_KEY` | Used for embeddings and live answers unless overridden |

`query --live-llm` works the same way for one-shot runs.

---

## `route` — classifier only (no cache, no embeddings)

```bash
gated-semantic-cache route "question one" "question two"
gated-semantic-cache route -m /path/to/router.pkl "hello"
```

Optional `-m` loads a saved classifier pickle. No `OPENAI_API_KEY` required.

---

## `eval` — offline benchmarks

```bash
gated-semantic-cache eval routing --folds 4
gated-semantic-cache eval shadow
gated-semantic-cache eval structured
gated-semantic-cache eval coverage
gated-semantic-cache eval queries-regression --mode routing
gated-semantic-cache eval queries-regression --mode pipeline   # uses OpenAI embeddings; needs key
```

`queries-regression` defaults `queries-file` to `tests/queries.txt` in the dev tree when omitted.

---

## `cache` — durable SQLite + FAISS snapshot

Data persists across processes. Default database:

1. `GATED_SEMANTIC_CACHE_DB` if set  
2. Otherwise `./.gated-semantic-cache/cache.sqlite3` under the **current working directory**

Override with `--db /path/to/cache.sqlite3`.

Namespace (`--namespace`) partitions rows in SQLite and picks the FAISS sidecar next to the DB.

### `cache put`

Writes exact row + optional semantic row + anchors, then saves the FAISS snapshot.

```bash
gated-semantic-cache cache put \
  -q "What is semantic caching?" \
  --response-json '{"answer":"Reuse of stored responses","success":true}'
```

| Flag | Meaning |
|------|---------|
| `--semantic-mode` | `auto` \| `always` \| `never` — how inserts follow routing for ANN indexing (default `always`) |
| `--scope KEY=VALUE` | Repeatable; isolation keys for `put` |
| `--ttl-seconds` | Default `3600`; semantic row expiry metadata |
| `--no-ttl` | Store semantic row with no `expires_at` |
| `--metadata-json` | JSON object merged into entry metadata |
| `--force-rebuild-index` | On open: ignore FAISS snapshot, rebuild from DB |

### `cache get`

Lookup through `SemanticCache.get` (exact + semantic per `--semantic-mode`).

```bash
gated-semantic-cache cache get -q "What is semantic caching?" --no-judge
```

| Flag | Meaning |
|------|---------|
| `--semantic-mode` | `auto` \| `always` \| `never` — retrieval behavior (default `always`) |
| `--scope KEY=VALUE` | Repeatable |
| `--no-judge` | Disable neighbor-judge gray-zone policy for this run |
| `--semantic-threshold` | Similarity floor (default env or `0.86`) |

JSON output: `hit` boolean; when hit, `source`, `payload`, `similarity`, `trace`.

### `cache repl`

Interactive `cache get` loop; scope is fixed at startup from `--scope` pairs.

### `cache stats`

Global row counts for the SQLite file. **No OpenAI calls.**

```bash
gated-semantic-cache cache stats
```

### `cache clear`

Deletes all rows and the FAISS snapshot for **one** `--namespace`. Requires **`--yes`**.

```bash
gated-semantic-cache cache clear --namespace default --yes
```

---

## Shared environment variables

| Variable | Used for |
|----------|-----------|
| `OPENAI_API_KEY` | Embeddings (required for CLI/eval today) and optional cloud judge |
| `OPENAI_MODEL` | Default embedding model (`text-embedding-3-small`) |
| `SEMANTIC_THRESHOLD` | Default cosine floor (`0.86`) |
| `GATED_SEMANTIC_CACHE_DB` | Default SQLite path for `ask`, `chat`, and `cache` |
| `SEMANTIC_CACHE_LIVE_MODEL` | Chat model for `ask`/`chat` misses and `query`/`repl --live-llm` |
| `SEMANTIC_CACHE_LIVE_BASE_URL` | OpenAI-compatible live-answer API (e.g. `http://localhost:11434/v1` for Ollama) |
| `SEMANTIC_CACHE_LIVE_API_KEY` | Optional separate key for live answers |
| `NEIGHBOR_JUDGE_ENABLED` | Explicit judge override: `0` disables; when unset, a configured backend enables it automatically |
| `SEMANTIC_CACHE_JUDGE_BASE_URL` | Local OpenAI-compatible judge API (e.g. `http://localhost:11434/v1` for Ollama) |
| `SEMANTIC_CACHE_JUDGE_MODEL` | Judge model (`gpt-5-mini` cloud default; `llama3.1:8b` local default) |
| `SEMANTIC_CACHE_JUDGE_TIMEOUT_SECONDS` | Judge HTTP timeout (use `30` for Ollama under load) |
| `NEIGHBOR_JUDGE_SIMILARITY_CEILING` | Fallback if `--neighbor-judge-ceiling` omitted |
| `NEIGHBOR_JUDGE_AMBIGUITY_MARGIN` | Fallback if `--neighbor-judge-ambiguity-margin` omitted |
| `NEIGHBOR_JUDGE_MAX_CALLS` | Fallback if `--neighbor-judge-max-calls` omitted |
| `SEMANTIC_OK_MIN_ROUTE_CONFIDENCE` | Fallback for `--semantic-ok-min-route-confidence` (`query` / `repl`) |

The bounded neighbor judge runs after retrieval only for candidates needing verification. It is enabled automatically when `OPENAI_API_KEY` or `SEMANTIC_CACHE_JUDGE_BASE_URL` is configured; set `NEIGHBOR_JUDGE_ENABLED=0` or pass `--no-judge` to opt out. Its prompt uses a truncated answer preview and bounded context, and its compact JSON response is capped at 128 tokens. Tune with `SEMANTIC_CACHE_JUDGE_MODEL`, `SEMANTIC_CACHE_JUDGE_TIMEOUT_SECONDS`, and `SEMANTIC_CACHE_JUDGE_REASONING_EFFORT`.

### Fast judge backends: Ollama or Groq

Ollama serves the **gray-zone judge only**. Embeddings still come from OpenAI (`OPENAI_API_KEY`); a local judge does not switch embedding backends.

```bash
brew install ollama
brew services start ollama
ollama pull llama3.1:8b
```

Add to `.env`:

```bash
NEIGHBOR_JUDGE_ENABLED=1
SEMANTIC_CACHE_JUDGE_BASE_URL=http://localhost:11434/v1
SEMANTIC_CACHE_JUDGE_MODEL=llama3.1:8b
SEMANTIC_CACHE_JUDGE_TIMEOUT_SECONDS=30
```

When `SEMANTIC_CACHE_JUDGE_BASE_URL` is set, the judge uses that OpenAI-compatible endpoint even if `OPENAI_API_KEY` is present. **Set `SEMANTIC_CACHE_JUDGE_MODEL` to a model the endpoint serves** (e.g. `llama3.1:8b` for Ollama). Leaving `gpt-5-mini` in `.env` from a cloud setup will make Ollama fail every judge call.

For Groq, use its OpenAI-compatible endpoint and a Groq API key:

```bash
SEMANTIC_CACHE_JUDGE_BASE_URL=https://api.groq.com/openai/v1
SEMANTIC_CACHE_JUDGE_API_KEY=...
SEMANTIC_CACHE_JUDGE_MODEL=llama-3.1-8b-instant
SEMANTIC_CACHE_JUDGE_TIMEOUT_SECONDS=5
```

Re-run the banking trap benchmark:

```bash
python3 -m gated_semantic_cache.eval.banking_adversarial_eval --suite full100 \
  --report-json docs/banking_adversarial_report_full100_ollama.json
```

---

## Tips

- **`query` vs `cache`**: `query` exercises an **ephemeral** pipeline (unless you only care about one-shot behavior). Use **`cache put` / `cache get`** to verify **restart-safe** behavior or multi-session workflows.
- **Embedding dimension**: If you change `--openai-dimensions` or model, existing FAISS snapshots may be incompatible; use **`--force-rebuild-index`** or delete the namespace sidecar files after clearing data.
- **Help**: `gated-semantic-cache <command> --help` (e.g. `gated-semantic-cache cache put --help`).
