# Documentation

This index separates current user documentation from research reports and
historical design material.

## Start here

- [Project README](../README.md) — installation, two-minute demo, Python API,
  LangChain integration, and headline results
- [CLI user guide](cli_user_guide.md) — command and environment reference
- [Design](design.md) — current decision pipeline and safety invariants
- [Evaluation reproducibility](eval_reproducibility.md) — datasets, settings,
  commands, and artifact policy
- [Decision trace example](decision_trace_example.md) — one identifier swap
  from routing decision to live fallback

## Public evidence

- [Evaluation summary](eval_summary_report.md) — synthesis across general and
  adversarial benchmarks
- [Banking adversarial report](banking_adversarial_report_full100.json) —
  primary machine-readable same-embedding comparison
- [Quora reports](quora_pairs_eval/) — general paraphrase evaluation
- [Finance comparison](finance_pairs_eval/finance_adversarial_comparison.md)
- [Healthcare comparison](queries_pairs_eval/queries_pairs_comparison.md)

The adversarial suites are curated research evaluations, not estimates of
production incident rates or guarantees for unseen traffic.

## Publication draft

- [Engineering article draft](blog_draft.md) — public narrative under editorial
  review; figures are generated from the banking report
- [LinkedIn post draft](linkedin_post_draft.md) — concise native launch post
- [Publication guide](publication_guide.md) — Medium metadata, image assets, and
  launch order

## Maintainer and historical material

- [TODO](TODO.md) — implementation backlog
- [Public Python API plan](public_python_api_plan.md) — historical API planning
- [Implementation contract](implementation_contract.md) — build-time design
  constraints
- [Legacy evaluation asset map](legacy_eval_asset_map.md) — mapping from
  archived comparison fixtures to the current engine

Maintainer and historical documents may describe deferred work. Current
behavior is defined by the package code, tests, README, and reproducibility
guide.
