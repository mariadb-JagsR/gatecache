from pathlib import Path

import json
import pytest

from gated_semantic_cache.eval.banking77_pairs_eval import (
    default_banking77_report_path,
    load_banking77_pairs,
    load_banking77_utterances,
    run_banking77_pairs_eval,
    sample_banking77_pairs,
    write_banking77_pair_report,
)
from gated_semantic_cache.eval.reuse_equivalence_labeler import ReuseEquivalenceLabel


FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "banking77_sample.json"


def test_parse_banking77_csv_handles_spaced_headers() -> None:
    from gated_semantic_cache.eval.banking77_pairs_eval import _parse_banking77_csv

    csv_text = "text,category \nWhen will my card arrive?,card_arrival\nStill waiting on card?,card_arrival\n"
    utterances = _parse_banking77_csv(csv_text)
    assert len(utterances) == 2
    assert utterances[0].intent == "card_arrival"
    assert utterances[0].label == utterances[1].label


def test_load_banking77_utterances_from_fixture() -> None:
    utterances = load_banking77_utterances(FIXTURE_PATH)
    assert len(utterances) == 11
    assert utterances[0].intent == "card_arrival"
    assert utterances[0].label == 11


def test_sample_banking77_pairs_balanced() -> None:
    utterances = load_banking77_utterances(FIXTURE_PATH)
    pairs = sample_banking77_pairs(utterances, limit=4, seed=42, balanced=True)
    assert len(pairs) == 4
    assert sum(1 for pair in pairs if pair.same_intent) == 2
    assert sum(1 for pair in pairs if not pair.same_intent) == 2


def test_load_banking77_pairs_is_reproducible() -> None:
    first = load_banking77_pairs(FIXTURE_PATH, limit=6, seed=7, balanced=True)
    second = load_banking77_pairs(FIXTURE_PATH, limit=6, seed=7, balanced=True)
    assert [pair.pair_id for pair in first] == [pair.pair_id for pair in second]


def test_default_banking77_report_path_is_under_docs() -> None:
    path = default_banking77_report_path(
        limit=200,
        seed=42,
        judge_enabled=True,
        route_policy="semantic_ok",
        semantic_threshold=0.86,
        split="train",
        label_mode="llm",
        run_at=__import__("datetime").datetime(2026, 6, 24, 12, 0, 0, tzinfo=__import__("datetime").timezone.utc),
    )
    assert path.name.startswith("banking77_train_llm-labels_limit200_seed42_judge-on_semantic_ok_thresh0p86_")
    assert "banking77_pairs_eval" in str(path)


def test_write_banking77_pair_report_roundtrip(tmp_path: Path) -> None:
    from gated_semantic_cache.eval.banking77_pairs_eval import Banking77PairEvalReport
    from gated_semantic_cache.eval.cache_hit_metrics import CacheHitMetrics

    metrics = CacheHitMetrics(
        total_pairs=2,
        duplicate_pairs=1,
        non_duplicate_pairs=1,
        total_hits=1,
        correct_hits=1,
        false_positives=0,
        false_negatives=0,
        true_negatives=1,
        routing_blocked=0,
    )
    report = Banking77PairEvalReport(
        dataset_path=str(FIXTURE_PATH),
        model="text-embedding-3-small",
        semantic_threshold=0.86,
        semantic_low_watermark=0.7,
        route_policy="semantic_ok",
        limit=2,
        seed=42,
        balanced=True,
        label_mode="intent",
        labeler_model=None,
        labels_cache_path=None,
        intent_label_agreement=None,
        metrics=metrics,
        rows=[],
    )
    out = tmp_path / "report.json"
    write_banking77_pair_report(report, out, judge_enabled=False)
    payload = out.read_text(encoding="utf-8")
    assert "label_mode" in payload
    assert "legacy proxy" in payload


@pytest.mark.skipif(
    __import__("os").environ.get("RUN_BANKING77_PAIRS_EVAL") != "1",
    reason="OpenAI-backed Banking77 eval; set RUN_BANKING77_PAIRS_EVAL=1 to run intentionally.",
)
def test_banking77_pairs_eval_smoke() -> None:
    from gated_semantic_cache.cli import _load_dotenv_files

    _load_dotenv_files()
    if not __import__("os").environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is required for the Banking77 pairs eval")

    report = run_banking77_pairs_eval(
        dataset_path=FIXTURE_PATH,
        limit=4,
        seed=42,
        balanced=True,
        label_mode="intent",
        route_policy="semantic_ok",
        neighbor_judge=None,
        progress_every=0,
    )
    assert report.metrics.total_pairs == 4
    assert report.metrics.duplicate_pairs == 2
    assert report.metrics.non_duplicate_pairs == 2


def test_run_banking77_pairs_eval_with_fake_llm_labels(tmp_path: Path) -> None:
    def fake_labeler(seed: str, probe: str) -> ReuseEquivalenceLabel:
        return ReuseEquivalenceLabel(
            reuse_equivalent=seed.lower() == probe.lower(),
            reason="exact_match_only",
            labeler_model="fake",
        )

    report = run_banking77_pairs_eval(
        dataset_path=FIXTURE_PATH,
        limit=4,
        seed=42,
        balanced=True,
        label_mode="llm",
        labels_cache_path=tmp_path / "labels.json",
        refresh_labels=True,
        equivalence_labeler=fake_labeler,
        label_only=True,
        label_progress_every=0,
    )
    assert report.label_mode == "llm"
    assert report.labeler_model == "fake"
    assert report.labels_cache_path is not None
    cached = json.loads(Path(report.labels_cache_path).read_text(encoding="utf-8"))
    assert len(cached["pairs"]) == 4
