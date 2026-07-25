# Contributing to GatedSemanticCache

GatedSemanticCache is an early-stage open-source project. Contributions that
improve safe reuse decisions, reproducibility, observability, and
domain-agnostic evaluation are welcome.

## Set up a development environment

Python 3.11 or newer is required.

```bash
git clone https://github.com/mariadb-JagsR/gated-semantic-cache.git
cd gated-semantic-cache
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,langchain]'
python -m pytest -q
```

The test suite is offline by default and uses deterministic embedding stubs.
Commands that call OpenAI require `OPENAI_API_KEY`; local judge or live-answer
paths can use an OpenAI-compatible server as described in `env.example`.

## Propose a change

1. Open an issue for substantial behavior or public API changes.
2. Keep the shared cache engine domain-agnostic. Add domain-specific scenarios
   under `gated_semantic_cache/eval/` or `tests/fixtures/`.
3. Add tests for changed behavior, including a must-reuse and must-not-reuse
   pair when applicable.
4. Run `python -m pytest -q`.
5. Update public documentation when defaults, commands, or trace fields change.

Precision is the primary safety objective: uncertain reuse must fail safe to a
live answer.

## Share an adversarial pair

You do not need to contribute code to help. Use the “Submit an adversarial trap
pair” issue form to share two prompts that look similar but should receive
different answers, or a paraphrase pair that should safely reuse.
