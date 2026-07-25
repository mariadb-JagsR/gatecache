"""Minimal GitHub-install example.

Set OPENAI_API_KEY before running:
    python examples/basic_cache.py
"""

from gated_semantic_cache import JudgePolicy, PutPolicy, SemanticCache


def main() -> None:
    cache = SemanticCache.from_sqlite(
        db_path=".gated-semantic-cache/example.sqlite3",
        namespace="example",
        default_judge_policy=JudgePolicy(enabled=False),
    )
    query = "What is semantic caching?"

    try:
        hit = cache.get(query, judge_policy=JudgePolicy(enabled=False))
        if hit is None:
            response = {"answer": "Reusing a prior answer for an equivalent query."}
            cache.put(query, response, policy=PutPolicy(semantic_mode="auto"))
            print("miss -> stored:", response["answer"])
        else:
            print(f"{hit.source}:", hit.payload["answer"])
    finally:
        cache.close()


if __name__ == "__main__":
    main()
