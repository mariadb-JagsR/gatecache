# Evaluation Data and Artifact Policy

The evidence behind GatedSemanticCache is intentionally inspectable. Curated
scenario definitions, labels used for release claims, and canonical reports
belong in Git. Timestamped reruns and easily downloaded bulk corpora do not all
need to be duplicated.

## What is preserved

| Evaluation | Scenario or input data | Canonical evidence |
|---|---|---|
| Banking adversarial (94 candidates) | `gated_semantic_cache/eval/banking_adversarial_eval.py` | `docs/banking_adversarial_report_full100.json` |
| Healthcare and operational pairs (12) | `tests/queries.txt` and labeled scenarios in `gated_semantic_cache/eval/queries_pairs_eval.py` | `docs/queries_pairs_eval/queries_pairs_comparison.md` and referenced JSON reports |
| Personal-finance adversarial pairs (32) | `tests/fixtures/finance_adversarial_pairs.json` | `docs/finance_pairs_eval/finance_adversarial_comparison.md` and referenced JSON reports |
| E-commerce adversarial (53 candidates) | `gated_semantic_cache/eval/ecommerce_adversarial_eval.py` | Scenario source and deterministic shape tests are committed; promote a model-specific report only when it supports a published claim |
| Banking77 release slice | `data/banking77/train.json` | `data/banking77/labels/train_seed42_limit200.json`; generated reports are promoted when cited |
| Quora paraphrase benchmark | Downloaded `data/quora/quora_duplicate_questions.tsv` | Pooled and per-run reports under `docs/quora_pairs_eval/` |

The Python scenario builders are data definitions, not hidden test logic: each
cached query, candidate query, expected reuse label, trap category, and rationale
is visible in the repository.

## Why some files remain ignored

- `data/quora/quora_duplicate_questions.tsv` is a 55 MB third-party download.
  The reproducibility guide records how to obtain it, while the reports used in
  public comparisons are committed.
- `docs/generated_eval_reports/` is a scratch area for reruns. Backend, model,
  prompt, and timestamp variations can produce many reports that do not support
  a release claim.
- Ollama and other model-specific reruns remain ignored until a document cites
  them as canonical evidence.

This policy avoids hiding evidence without turning Git into an undifferentiated
archive. A report should be promoted from the ignored area when a README,
article, release, or design decision depends on it.

## Third-party attribution

Banking77 is preserved with source and CC BY 4.0 attribution in
`data/banking77/README.md`. Other downloaded corpora must be reviewed for
license, attribution, and repository-size implications before being committed.
