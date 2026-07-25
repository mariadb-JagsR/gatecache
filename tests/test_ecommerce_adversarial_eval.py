"""Offline shape/label checks for the e-commerce adversarial suite (no network)."""

from __future__ import annotations

from collections import Counter

from gated_semantic_cache.eval.ecommerce_adversarial_eval import (
    PARAPHRASE,
    SUITES,
    _category_of,
    build_ecommerce_adversarial_scenarios,
)


def _candidates(scenarios):
    return [t for sc in scenarios for t in sc.tests]


def test_core53_shape() -> None:
    cands = _candidates(build_ecommerce_adversarial_scenarios())
    assert len(cands) == 53
    for t in cands:
        assert "::" in t.note and _category_of(t.note)


def test_label_category_consistency() -> None:
    for t in _candidates(build_ecommerce_adversarial_scenarios()):
        is_paraphrase = _category_of(t.note) == PARAPHRASE
        assert t.cache_hit is is_paraphrase, (t.note, t.cache_hit)


def test_suite_registry() -> None:
    assert set(SUITES) == {"core53"}


def test_trap_categories_present() -> None:
    by_cat = Counter(_category_of(t.note) for t in _candidates(build_ecommerce_adversarial_scenarios()))
    assert by_cat[PARAPHRASE] >= 20
    for trap in ("ID_SWAP", "ACTION", "FRESHNESS", "VARIANT_SWAP", "NEGATION"):
        assert by_cat[trap] >= 2, (trap, by_cat[trap])
