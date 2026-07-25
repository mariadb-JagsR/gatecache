from pathlib import Path

import pytest

from gated_semantic_cache.eval.reuse_equivalence_labeler import (
    ReuseEquivalenceLabel,
    ReuseEquivalenceLabelCache,
    default_labels_cache_path,
    label_pairs_with_cache,
    load_equivalence_label_cache,
    save_equivalence_label_cache,
)


class _FakePair:
    def __init__(self, pair_id: str, seed: str, probe: str, *, same_intent: bool = True) -> None:
        self.pair_id = pair_id
        self.seed_query = seed
        self.probe_query = probe
        self.seed_intent = "card_arrival"
        self.probe_intent = "card_arrival" if same_intent else "transfer"
        self.same_intent = same_intent


def test_default_labels_cache_path() -> None:
    path = default_labels_cache_path(split="train", seed=42, limit=200)
    assert path.name == "train_seed42_limit200.json"
    assert "banking77/labels" in str(path)


def test_label_pairs_with_cache_writes_and_reuses(tmp_path: Path) -> None:
    pairs = [
        _FakePair("p1", "When will my card arrive?", "Is my card still coming?"),
        _FakePair("p2", "Cancel my transfer", "Make a transfer", same_intent=False),
    ]
    calls: list[tuple[str, str]] = []

    def labeler(seed: str, probe: str) -> ReuseEquivalenceLabel:
        calls.append((seed, probe))
        reuse = seed != "Cancel my transfer"
        return ReuseEquivalenceLabel(reuse_equivalent=reuse, reason="test", labeler_model="fake-model")

    cache_path = tmp_path / "labels.json"
    first = label_pairs_with_cache(
        pairs,
        labeler=labeler,
        cache_path=cache_path,
        seed=42,
        limit=2,
        split="train",
        progress_every=0,
    )
    assert len(calls) == 2
    assert first["p1"].reuse_equivalent is True
    assert first["p2"].reuse_equivalent is False

    calls.clear()
    second = label_pairs_with_cache(
        pairs,
        labeler=labeler,
        cache_path=cache_path,
        seed=42,
        limit=2,
        split="train",
        progress_every=0,
    )
    assert calls == []
    assert second["p1"].reuse_equivalent is True

    loaded = load_equivalence_label_cache(cache_path)
    assert loaded.labeler_model == "fake-model"
    assert loaded.pairs["p1"]["reuse_equivalent"] is True


def test_label_pairs_with_cache_relabels_invalid_entries(tmp_path: Path) -> None:
    pairs = [_FakePair("p1", "When will my card arrive?", "Is my card still coming?")]
    cache_path = tmp_path / "labels.json"
    save_equivalence_label_cache(
        ReuseEquivalenceLabelCache(
            version=1,
            labeler_model="fake",
            seed=42,
            limit=1,
            split="train",
            labeled_at="2026-01-01T00:00:00+00:00",
            pairs={
                "p1": {
                    "seed_query": pairs[0].seed_query,
                    "probe_query": pairs[0].probe_query,
                    "seed_intent": "card_arrival",
                    "probe_intent": "card_arrival",
                    "same_intent": True,
                    "reuse_equivalent": False,
                    "reason": "labeler_error",
                    "labeler_model": "fake",
                }
            },
        ),
        cache_path,
    )
    calls: list[tuple[str, str]] = []

    def labeler(seed: str, probe: str) -> ReuseEquivalenceLabel:
        calls.append((seed, probe))
        return ReuseEquivalenceLabel(reuse_equivalent=True, reason="paraphrase", labeler_model="fake-model")

    result = label_pairs_with_cache(
        pairs,
        labeler=labeler,
        cache_path=cache_path,
        seed=42,
        limit=1,
        split="train",
        progress_every=0,
    )
    assert calls == [("When will my card arrive?", "Is my card still coming?")]
    assert result["p1"].reuse_equivalent is True


def test_save_and_load_equivalence_label_cache_roundtrip(tmp_path: Path) -> None:
    cache = ReuseEquivalenceLabelCache(
        version=1,
        labeler_model="gpt-test",
        seed=7,
        limit=10,
        split="test",
        labeled_at="2026-01-01T00:00:00+00:00",
        pairs={"p1": {"reuse_equivalent": True, "reason": "paraphrase"}},
    )
    path = tmp_path / "cache.json"
    save_equivalence_label_cache(cache, path)
    loaded = load_equivalence_label_cache(path)
    assert loaded.pairs["p1"]["reuse_equivalent"] is True
