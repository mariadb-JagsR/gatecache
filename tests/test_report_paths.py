from pathlib import Path

from gated_semantic_cache.eval.report_paths import portable_report_path


def test_repository_path_is_reported_relative() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    assert portable_report_path(repo_root / "tests" / "queries.txt") == "tests/queries.txt"


def test_external_absolute_path_does_not_leak_parent_directories() -> None:
    assert portable_report_path("/private/tmp/example.tsv") == "example.tsv"


def test_relative_path_stays_relative() -> None:
    assert portable_report_path("data/quora/questions.tsv") == "data/quora/questions.tsv"
