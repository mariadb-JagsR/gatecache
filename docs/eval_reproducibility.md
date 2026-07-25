# Reproducible Evals

This page records the evals we use for release evidence and the exact commands to regenerate reports. Generated JSON reports are artifacts; keep curated baseline reports when they are referenced by docs, but do not commit every timestamped rerun.

## Common Setup

All evals use OpenAI embeddings for now:

```bash
cp env.example .env
$EDITOR .env
```

Minimum:

```bash
OPENAI_API_KEY=...
OPENAI_MODEL=text-embedding-3-small
SEMANTIC_THRESHOLD=0.86
SEMANTIC_LOW_WATERMARK=0.70
```

For cloud gray-zone judging:

```bash
NEIGHBOR_JUDGE_ENABLED=1
SEMANTIC_CACHE_JUDGE_MODEL=gpt-5-mini
SEMANTIC_CACHE_JUDGE_TIMEOUT_SECONDS=30
```

For local Ollama judging:

```bash
brew install ollama
brew services start ollama          # or: ollama serve
ollama pull llama3.1:8b

NEIGHBOR_JUDGE_ENABLED=1
SEMANTIC_CACHE_JUDGE_BASE_URL=http://localhost:11434/v1
SEMANTIC_CACHE_JUDGE_MODEL=llama3.1:8b
SEMANTIC_CACHE_JUDGE_TIMEOUT_SECONDS=60
```

## Fast Offline Checks

The complete suite requires no model credentials and is the same command used
by CI. Tests that exercise optional online evaluations skip when credentials or
datasets are unavailable:

```bash
python -m pytest -q
```

## Banking Adversarial Suite

This is the main “similarity is not safety” benchmark. It compares the gated
pipeline with a cosine-only baseline on the same banking paraphrases and traps.
The historical suite name is `full100`, but the curated report currently
contains 94 candidates: 27 should-reuse paraphrases and 67 must-not-reuse traps.

The committed headline report was produced with the neighbor judge enabled.
Set `NEIGHBOR_JUDGE_ENABLED=1` and configure either the cloud or local judge
shown above before reproducing those figures.

```bash
python -m gated_semantic_cache.eval.banking_adversarial_eval \
  --suite full100 \
  --design-threshold 0.86 \
  --baseline-threshold 0.85 \
  --report-json docs/banking_adversarial_report_full100.json
```

The curated baseline report is `docs/banking_adversarial_report_full100.json`.

For an Ollama judge rerun, write to an ignored artifact path:

```bash
python -m gated_semantic_cache.eval.banking_adversarial_eval \
  --suite full100 \
  --design-threshold 0.86 \
  --baseline-threshold 0.85 \
  --report-json docs/generated_eval_reports/banking_adversarial_full100_ollama_8b.json
```

## Banking77 Real Query Pairs

Banking77 evals sample real online-banking customer queries. Pair sampling is deterministic for a fixed split, limit, seed, and `--balanced` setting.

Download the public dataset once:

```bash
gated-semantic-cache eval banking77-pairs \
  --split train \
  --download \
  --download-only
```

Run the LLM-labeled release slice:

```bash
gated-semantic-cache eval banking77-pairs \
  --split train \
  --limit 200 \
  --seed 42 \
  --label-mode llm \
  --labels-cache data/banking77/labels/train_seed42_limit200.json \
  --semantic-threshold 0.86 \
  --semantic-low-watermark 0.70 \
  --route-policy semantic_ok \
  --progress-every 25 \
  --label-progress-every 10 \
  --report-json docs/generated_eval_reports/banking77_train_llm_limit200_seed42.json
```

Notes:

- `data/banking77/*.json` and `data/banking77/labels/*.json` are local caches and are gitignored.
- `--label-mode llm` labels answer reuse equivalence, not just Banking77 intent equality.
- Use `--refresh-labels` only when intentionally regenerating labels.
- Use `--label-only` to populate or refresh label caches without running cache evaluation.

For a no-LLM smoke test of sampling and report writing, use the tests:

```bash
python -m pytest tests/test_banking77_pairs_eval.py
```

## E-Commerce Adversarial Suite

This suite stresses retail support traps: order IDs, SKUs, variants, freshness, action requests, and negation.

Cloud judge:

```bash
python -m gated_semantic_cache.eval.ecommerce_adversarial_eval \
  --suite core53 \
  --design-threshold 0.86 \
  --baseline-threshold 0.85 \
  --report-json docs/generated_eval_reports/ecommerce_core53_gpt5mini.json
```

Ollama judge:

```bash
SEMANTIC_CACHE_JUDGE_BASE_URL=http://localhost:11434/v1 \
SEMANTIC_CACHE_JUDGE_MODEL=llama3.1:8b \
python -m gated_semantic_cache.eval.ecommerce_adversarial_eval \
  --suite core53 \
  --design-threshold 0.86 \
  --baseline-threshold 0.85 \
  --report-json docs/generated_eval_reports/ecommerce_core53_ollama_8b.json
```

Offline shape checks:

```bash
python -m pytest tests/test_ecommerce_adversarial_eval.py
```

## Queries Pair Eval

This is the curated `tests/queries.txt` pair benchmark for healthcare-like and general traps.

Honest router + judge:

```bash
gated-semantic-cache eval queries-pairs \
  --route-policy honest \
  --semantic-threshold 0.86 \
  --semantic-low-watermark 0.70 \
  --report-json docs/generated_eval_reports/queries_pairs_honest_judge_on.json
```

Vector-only baseline:

```bash
gated-semantic-cache eval queries-pairs \
  --route-policy vector_only \
  --semantic-threshold 0.86 \
  --semantic-low-watermark 0.70 \
  --no-judge \
  --report-json docs/generated_eval_reports/queries_pairs_vector_only.json
```

## Artifact Policy

Use `docs/generated_eval_reports/` for ad hoc reruns. That directory is gitignored.
The complete inventory of committed scenario sources, third-party inputs,
labels, and canonical reports is in
[`evaluation_data.md`](evaluation_data.md).

Keep a generated report in version control only when:

- a README, blog draft, or eval summary links to it;
- it documents a release claim; and
- the command, seed, model, thresholds, judge backend, and label cache behavior are documented here.
