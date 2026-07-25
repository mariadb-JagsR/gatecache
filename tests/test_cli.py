import argparse

from gated_semantic_cache.api import JudgePolicy, SemanticCache
from gated_semantic_cache.cli import (
    _ensure_repl_thread_scope,
    build_default_pipeline,
    build_parser,
    run_persistent_ask,
    run_single_query,
)
from gated_semantic_cache.embeddings.backends import embedding_dim_for_openai_model, make_constant_unit_embedder
from gated_semantic_cache.models.context import RequestContext


def test_cli_query_returns_trace_and_latency() -> None:
    ctx = RequestContext(semantic_threshold=0.55)
    row = run_single_query("Lookup order #Z999 status", context=ctx)
    assert row["source"] == "live"
    assert "total_latency_ms" in row
    tr = row["trace"]
    assert tr["routing_label"] == "EXACT_ONLY"
    assert tr["structured_extraction_attempted"] is True
    assert "exact_cache_key_sha256" in tr


def test_parser_query_subcommand() -> None:
    args = build_parser().parse_args(["query", "-q", "hello"])
    assert args.command == "query"
    assert args.query == "hello"


def test_parser_ask_subcommand_defaults_to_persistent_flow() -> None:
    args = build_parser().parse_args(["ask", "hello", "--stub-live", "--no-judge"])
    assert args.command == "ask"
    assert args.query == "hello"
    assert args.stub_live is True
    assert args.db is None
    assert args.route_policy == "honest"


def test_parser_ask_accepts_vector_only_route_policy() -> None:
    args = build_parser().parse_args(["ask", "hello", "--stub-live", "--route-policy", "vector_only"])
    assert args.command == "ask"
    assert args.route_policy == "vector_only"


def test_parser_query_live_llm_flag() -> None:
    args = build_parser().parse_args(["query", "-q", "hello", "--live-llm", "--live-model", "gpt-4o-mini"])
    assert args.live_llm is True
    assert args.live_model == "gpt-4o-mini"


def test_parser_eval_routing() -> None:
    args = build_parser().parse_args(["eval", "routing", "--folds", "2"])
    assert args.command == "eval"
    assert args.eval_command == "routing"
    assert args.folds == 2


def test_parser_eval_queries_regression() -> None:
    args = build_parser().parse_args(["eval", "queries-regression", "--mode", "routing"])
    assert args.command == "eval"
    assert args.eval_command == "queries-regression"
    assert args.mode == "routing"


def test_parser_cache_get() -> None:
    args = build_parser().parse_args(["cache", "get", "-q", "hello", "--no-judge"])
    assert args.command == "cache"
    assert args.cache_command == "get"
    assert args.query == "hello"


def test_parser_cache_stats_no_openai_branch() -> None:
    args = build_parser().parse_args(["cache", "stats"])
    assert args.command == "cache"
    assert args.cache_command == "stats"


def test_repl_default_thread_scope_is_minted() -> None:
    args = argparse.Namespace(thread_scope=None)
    thread_scope = _ensure_repl_thread_scope(args)

    assert thread_scope.startswith("repl-")
    assert args.thread_scope == thread_scope


def test_repl_preserves_explicit_thread_scope() -> None:
    args = argparse.Namespace(thread_scope="thread-1")
    thread_scope = _ensure_repl_thread_scope(args)

    assert thread_scope == "thread-1"
    assert args.thread_scope == "thread-1"


def test_parser_cache_repl_accepts_thread_scope() -> None:
    args = build_parser().parse_args(["cache", "repl", "--thread-scope", "thread-1", "--no-judge"])

    assert args.command == "cache"
    assert args.cache_command == "repl"
    assert args.thread_scope == "thread-1"


def test_shared_pipeline_exact_hit_second_query() -> None:
    """Same pipeline instance: second identical query hits exact cache."""
    pl = build_default_pipeline()
    ctx = RequestContext()
    r1 = run_single_query("What is semantic caching?", context=ctx, pipeline=pl)
    r2 = run_single_query("What is semantic caching?", context=ctx, pipeline=pl)
    assert r1["trace"]["exact_cache_hit"] is False
    assert r2["trace"]["exact_cache_hit"] is True
    assert r2["source"] == "exact_cache"


def test_persistent_ask_live_then_exact_hit(tmp_path) -> None:
    dim = embedding_dim_for_openai_model("text-embedding-3-small")
    cache = SemanticCache.from_sqlite(
        db_path=tmp_path / "cache.sqlite3",
        namespace="ask-test",
        embedder=make_constant_unit_embedder(dimension=dim),
        default_judge_policy=JudgePolicy(enabled=False),
        use_default_llm_judge=False,
    )

    def live(query, _context):
        return {"answer": f"answer for {query}", "success": True}

    try:
        first = run_persistent_ask(
            "What is semantic caching?",
            cache=cache,
            live_answer=live,
            judge_policy=JudgePolicy(enabled=False),
            semantic_threshold=0.5,
        )
        second = run_persistent_ask(
            "What is semantic caching?",
            cache=cache,
            live_answer=live,
            judge_policy=JudgePolicy(enabled=False),
            semantic_threshold=0.5,
        )
    finally:
        cache.close()

    assert first["source"] == "live"
    assert first["stored"] is True
    assert second["source"] == "exact_cache"
    assert second["answer"] == "answer for What is semantic caching?"


def test_persistent_ask_semantic_hit_survives_restart(tmp_path) -> None:
    dim = embedding_dim_for_openai_model("text-embedding-3-small")
    db = tmp_path / "cache.sqlite3"
    embedder = make_constant_unit_embedder(dimension=dim)

    def live(query, _context):
        return {"answer": f"stored from {query}", "success": True}

    c1 = SemanticCache.from_sqlite(
        db_path=db,
        namespace="ask-test",
        embedder=embedder,
        default_judge_policy=JudgePolicy(enabled=False),
        use_default_llm_judge=False,
    )
    try:
        first = run_persistent_ask(
            "What is semantic caching?",
            cache=c1,
            live_answer=live,
            judge_policy=JudgePolicy(enabled=False),
            semantic_threshold=0.5,
        )
    finally:
        c1.close()

    c2 = SemanticCache.from_sqlite(
        db_path=db,
        namespace="ask-test",
        embedder=embedder,
        default_judge_policy=JudgePolicy(enabled=False),
        use_default_llm_judge=False,
    )
    try:
        second = run_persistent_ask(
            "Explain semantic caching",
            cache=c2,
            live_answer=live,
            judge_policy=JudgePolicy(enabled=False),
            semantic_threshold=0.5,
        )
    finally:
        c2.close()

    assert first["source"] == "live"
    assert second["source"] == "semantic_cache"
    assert second["answer"] == "stored from What is semantic caching?"
    assert second["similarity"] is not None


def test_persistent_ask_vector_only_can_reuse_identifier_trap(tmp_path) -> None:
    dim = embedding_dim_for_openai_model("text-embedding-3-small")
    cache = SemanticCache.from_sqlite(
        db_path=tmp_path / "cache.sqlite3",
        namespace="ask-test",
        embedder=make_constant_unit_embedder(dimension=dim),
        default_judge_policy=JudgePolicy(enabled=False),
        use_default_llm_judge=False,
    )

    def live(query, _context):
        return {"answer": f"stored from {query}", "success": True}

    try:
        first = run_persistent_ask(
            "Show the dispute details for case D-7781",
            cache=cache,
            live_answer=live,
            judge_policy=JudgePolicy(enabled=False),
            semantic_threshold=0.5,
            route_policy="vector_only",
        )
        second = run_persistent_ask(
            "Show the dispute details for case D-7782",
            cache=cache,
            live_answer=live,
            judge_policy=JudgePolicy(enabled=False),
            semantic_threshold=0.5,
            route_policy="vector_only",
        )
    finally:
        cache.close()

    assert first["source"] == "live"
    assert second["source"] == "semantic_cache"
    assert second["answer"] == "stored from Show the dispute details for case D-7781"
    assert second["trace"]["routing_label"] == "VECTOR_ONLY"


def test_persistent_ask_honest_route_rejects_identifier_trap(tmp_path) -> None:
    dim = embedding_dim_for_openai_model("text-embedding-3-small")
    cache = SemanticCache.from_sqlite(
        db_path=tmp_path / "cache.sqlite3",
        namespace="ask-test",
        embedder=make_constant_unit_embedder(dimension=dim),
        default_judge_policy=JudgePolicy(enabled=False),
        use_default_llm_judge=False,
    )

    def live(query, _context):
        return {"answer": f"stored from {query}", "success": True}

    try:
        first = run_persistent_ask(
            "Show the dispute details for case D-7781",
            cache=cache,
            live_answer=live,
            judge_policy=JudgePolicy(enabled=False),
            semantic_threshold=0.5,
            route_policy="honest",
        )
        second = run_persistent_ask(
            "Show the dispute details for case D-7782",
            cache=cache,
            live_answer=live,
            judge_policy=JudgePolicy(enabled=False),
            semantic_threshold=0.5,
            route_policy="honest",
        )
    finally:
        cache.close()

    assert first["source"] == "live"
    assert second["source"] == "live"
    assert second["answer"] == "stored from Show the dispute details for case D-7782"
