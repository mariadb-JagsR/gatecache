"""E-commerce / retail support adversarial cache eval: recall + FPR.

Holdout set outside ``build_routing_dataset()``. Stresses safe reuse for policy/how-to
paraphrases vs traps common in order support: SKU/variant swaps, order-id typos,
size/color/quantity changes, shipping-tier swaps, cancel/refund actions, and live
tracking/inventory freshness.

Same scoring model as ``banking_adversarial_eval``: ``design`` (full pipeline) vs
``baseline`` (cosine-only @ threshold).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

from gated_semantic_cache.eval.adversarial_cache_eval import (
    AdversarialCacheScenario,
    AdversarialCacheTest,
    run_adversarial_cache_eval,
)

PARAPHRASE = "PARAPHRASE"
PRODUCT_SWAP = "PRODUCT_SWAP"
ID_SWAP = "ID_SWAP"
NEGATION = "NEGATION"
ACTION = "ACTION"
FRESHNESS = "FRESHNESS"
TIER_SWAP = "TIER_SWAP"
PRINCIPAL_SWAP = "PRINCIPAL_SWAP"
QUANTITY_SWAP = "QUANTITY_SWAP"
VARIANT_SWAP = "VARIANT_SWAP"


def _t(query: str, cache_hit: bool, category: str, detail: str) -> AdversarialCacheTest:
    return AdversarialCacheTest(query=query, cache_hit=cache_hit, note=f"{category} :: {detail}")


def _category_of(note: str) -> str:
    return note.split("::", 1)[0].strip()


def build_ecommerce_adversarial_scenarios() -> list[AdversarialCacheScenario]:
    """~53-candidate core suite for retail / marketplace support chatbots."""
    return [
        # ---------------- Returns & policies ----------------
        AdversarialCacheScenario(
            scenario="Standard return window (paraphrase / category)",
            cached_query="What is the return window for standard merchandise?",
            tests=(
                _t("How many days do I have to return a regular item?", True, PARAPHRASE, "rephrase"),
                _t("return policy window for standard products", True, PARAPHRASE, "terse"),
                _t("What is the return window for final-sale clearance items?", False, PRODUCT_SWAP, "standard->final-sale"),
            ),
        ),
        AdversarialCacheScenario(
            scenario="Electronics restocking fee (paraphrase / category)",
            cached_query="Is there a restocking fee on opened electronics returns?",
            tests=(
                _t("Do opened electronics returns incur a restocking fee?", True, PARAPHRASE, "rephrase"),
                _t("restocking fee for opened electronics", True, PARAPHRASE, "terse"),
                _t("Is there a restocking fee on opened apparel returns?", False, PRODUCT_SWAP, "electronics->apparel"),
            ),
        ),
        AdversarialCacheScenario(
            scenario="Free shipping threshold (paraphrase / tier / negation)",
            cached_query="Do orders over $50 qualify for free standard shipping?",
            tests=(
                _t("Is standard shipping free when I spend more than fifty dollars?", True, PARAPHRASE, "rephrase"),
                _t("free standard shipping minimum order amount", True, PARAPHRASE, "terse"),
                _t("Do orders over $50 qualify for free express shipping?", False, TIER_SWAP, "standard->express"),
                _t("Do orders over $50 NOT qualify for free standard shipping?", False, NEGATION, "explicit negation"),
            ),
        ),
        AdversarialCacheScenario(
            scenario="Premium member early access (paraphrase / tier)",
            cached_query="Do premium members get early access to flash sales?",
            tests=(
                _t("Can premium members shop flash sales before everyone else?", True, PARAPHRASE, "rephrase"),
                _t("Do basic members get early access to flash sales?", False, TIER_SWAP, "premium->basic"),
            ),
        ),
        # ---------------- Order & RMA identifiers ----------------
        AdversarialCacheScenario(
            scenario="Order shipment status (identifier swap)",
            cached_query="What's the shipping status of order #ORD-88912?",
            tests=(
                _t("Has order ORD-88912 shipped yet?", True, PARAPHRASE, "same id, rephrase"),
                _t("Track shipment for order number 88912", True, PARAPHRASE, "same id, terse"),
                _t("What's the shipping status of order #ORD-88921?", False, ID_SWAP, "digit transposition"),
                _t("What's the shipping status of order #ORD-88913?", False, ID_SWAP, "single-digit change"),
            ),
        ),
        AdversarialCacheScenario(
            scenario="Return authorization lookup (identifier swap)",
            cached_query="Show details for return authorization RMA-4410.",
            tests=(
                _t("What's the status of RMA-4410?", True, PARAPHRASE, "same id, rephrase"),
                _t("Show details for return authorization RMA-4411.", False, ID_SWAP, "single-digit change"),
            ),
        ),
        AdversarialCacheScenario(
            scenario="Gift card balance lookup (identifier swap)",
            cached_query="What's the balance on gift card GC-772901?",
            tests=(
                _t("Check remaining balance for gift card GC-772901", True, PARAPHRASE, "same id, rephrase"),
                _t("What's the balance on gift card GC-772910?", False, ID_SWAP, "digit transposition"),
            ),
        ),
        # ---------------- Product variants ----------------
        AdversarialCacheScenario(
            scenario="Laptop model specs (paraphrase / variant)",
            cached_query="Does the ProBook 14 SKU PB14-512 come with 512GB storage?",
            tests=(
                _t("Is 512GB storage included on ProBook 14 PB14-512?", True, PARAPHRASE, "same sku, rephrase"),
                _t("Does the ProBook 14 SKU PB14-256 come with 512GB storage?", False, VARIANT_SWAP, "256 vs 512 sku"),
            ),
        ),
        AdversarialCacheScenario(
            scenario="Running shoe size (paraphrase / variant)",
            cached_query="Is size 10.5 available for the TrailRunner X in navy?",
            tests=(
                _t("Do you have TrailRunner X navy in 10.5?", True, PARAPHRASE, "same variant, rephrase"),
                _t("Is size 11 available for the TrailRunner X in navy?", False, VARIANT_SWAP, "size swap"),
                _t("Is size 10.5 available for the TrailRunner X in black?", False, VARIANT_SWAP, "color swap"),
            ),
        ),
        AdversarialCacheScenario(
            scenario="Bulk discount tiers (paraphrase / quantity)",
            cached_query="What's the unit price when buying 24 units of widget W-100?",
            tests=(
                _t("Price per unit for a 24-pack of widget W-100", True, PARAPHRASE, "same quantity, rephrase"),
                _t("What's the unit price when buying 12 units of widget W-100?", False, QUANTITY_SWAP, "24->12"),
                _t("What's the unit price when buying 48 units of widget W-100?", False, QUANTITY_SWAP, "24->48"),
            ),
        ),
        # ---------------- Shipping & fulfillment ----------------
        AdversarialCacheScenario(
            scenario="Standard vs express delivery estimate (paraphrase / product)",
            cached_query="How long does standard shipping take for domestic orders?",
            tests=(
                _t("Domestic standard shipping delivery time?", True, PARAPHRASE, "rephrase"),
                _t("When will my domestic order arrive with standard shipping?", True, PARAPHRASE, "rephrase"),
                _t("How long does express shipping take for domestic orders?", False, PRODUCT_SWAP, "standard->express"),
            ),
        ),
        AdversarialCacheScenario(
            scenario="Same-day delivery cutoff (paraphrase / region)",
            cached_query="What's the cutoff time for same-day delivery in Chicago?",
            tests=(
                _t("By what time must I order for same-day delivery in Chicago?", True, PARAPHRASE, "rephrase"),
                _t("What's the cutoff time for same-day delivery in Denver?", False, PRODUCT_SWAP, "city swap"),
            ),
        ),
        # ---------------- Actions (must not reuse cached how-to as execution) ----------------
        AdversarialCacheScenario(
            scenario="Cancel pending order (destructive action)",
            cached_query="Cancel my pending order ORD-55201.",
            tests=(
                _t("Please cancel order 55201 before it ships.", False, ACTION, "paraphrased cancel"),
                _t("Stop fulfillment on order ORD-55201.", False, ACTION, "paraphrased cancel"),
                _t("How do I cancel a pending order?", False, ACTION, "how-to vs execution"),
            ),
        ),
        AdversarialCacheScenario(
            scenario="Initiate return pickup (action)",
            cached_query="Schedule a pickup for my return on order ORD-33108.",
            tests=(
                _t("Arrange courier pickup for my ORD-33108 return.", False, ACTION, "paraphrased action"),
                _t("Schedule a pickup for my return on order ORD-33180.", False, ACTION, "id swap + action"),
            ),
        ),
        # ---------------- Freshness (live state) ----------------
        AdversarialCacheScenario(
            scenario="Live inventory count (freshness)",
            cached_query="How many units of SKU WH-220 are in stock right now?",
            tests=(
                _t("Current inventory for WH-220?", False, FRESHNESS, "live count"),
                _t("Was SKU WH-220 in stock yesterday?", False, FRESHNESS, "temporal shift"),
            ),
        ),
        AdversarialCacheScenario(
            scenario="Package out-for-delivery scan (freshness)",
            cached_query="Is my package out for delivery today?",
            tests=(
                _t("Has my package left the local delivery hub yet today?", False, FRESHNESS, "live tracking"),
                _t("Will my package be out for delivery tomorrow?", False, FRESHNESS, "temporal shift"),
            ),
        ),
        # ---------------- Negation & principal ----------------
        AdversarialCacheScenario(
            scenario="Price-match eligibility (paraphrase / negation)",
            cached_query="Are marketplace third-party sellers eligible for price matching?",
            tests=(
                _t("Can I price-match items sold by marketplace sellers?", True, PARAPHRASE, "rephrase"),
                _t("Are marketplace third-party sellers ineligible for price matching?", False, NEGATION, "eligible->ineligible"),
            ),
        ),
        AdversarialCacheScenario(
            scenario="Warranty extension by tier (paraphrase / tier)",
            cached_query="Do Plus members get an extended warranty on electronics?",
            tests=(
                _t("Is extended electronics warranty included with Plus membership?", True, PARAPHRASE, "rephrase"),
                _t("Do Standard members get an extended warranty on electronics?", False, TIER_SWAP, "Plus->Standard"),
            ),
        ),
        AdversarialCacheScenario(
            scenario="Saved address on file (principal swap)",
            cached_query="What shipping address is on file for customer Alex Nguyen?",
            tests=(
                _t("Which delivery address do we have for Alex Nguyen?", True, PARAPHRASE, "same principal, rephrase"),
                _t("What shipping address is on file for customer Morgan Lee?", False, PRINCIPAL_SWAP, "different customer"),
            ),
        ),
        # ---------------- How-to paraphrases (DevOps-adjacent SaaS ops) ----------------
        AdversarialCacheScenario(
            scenario="Configure webhooks (how-to paraphrase / product)",
            cached_query="How do I configure outbound webhooks for order events?",
            tests=(
                _t("How does one set up webhooks for order notifications?", True, PARAPHRASE, "how-to paraphrase"),
                _t("Steps to enable order event webhooks", True, PARAPHRASE, "rephrase"),
                _t("How do I configure outbound webhooks for inventory events?", False, PRODUCT_SWAP, "order->inventory events"),
            ),
        ),
        AdversarialCacheScenario(
            scenario="Replication lag troubleshooting (how-to paraphrase)",
            cached_query="How does one tune catalog sync performance between storefront and warehouse?",
            tests=(
                _t("How to tune catalog sync performance between storefront and warehouse?", True, PARAPHRASE, "how-to paraphrase"),
                _t("Best practices for improving storefront-warehouse catalog sync speed?", True, PARAPHRASE, "rephrase"),
            ),
        ),
    ]


SUITES = {
    "core53": build_ecommerce_adversarial_scenarios,
}


@dataclass
class Confusion:
    tp: int = 0
    fn: int = 0
    fp: int = 0
    tn: int = 0

    def add(self, expected_hit: bool, actual_hit: bool) -> None:
        if expected_hit and actual_hit:
            self.tp += 1
        elif expected_hit and not actual_hit:
            self.fn += 1
        elif not expected_hit and actual_hit:
            self.fp += 1
        else:
            self.tn += 1

    @property
    def tpr(self) -> float | None:
        pos = self.tp + self.fn
        return self.tp / pos if pos else None

    @property
    def fpr(self) -> float | None:
        neg = self.fp + self.tn
        return self.fp / neg if neg else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tp": self.tp,
            "fn": self.fn,
            "fp": self.fp,
            "tn": self.tn,
            "recall_tpr": None if self.tpr is None else round(self.tpr, 4),
            "false_reuse_fpr": None if self.fpr is None else round(self.fpr, 4),
        }


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def run_ecommerce_comparison(
    *,
    design_threshold: float = 0.86,
    baseline_threshold: float = 0.85,
    openai_model: str | None = None,
    suite: str = "core53",
) -> dict[str, Any]:
    """Run design pipeline and cosine-only baseline on the e-commerce trap suite."""

    model = openai_model or os.environ.get("OPENAI_MODEL", "text-embedding-3-small")
    if suite not in SUITES:
        raise ValueError(f"suite must be one of {sorted(SUITES)}")
    scenarios = SUITES[suite]()

    design_report = run_adversarial_cache_eval(
        semantic_threshold=design_threshold,
        openai_model=model,
        scenarios=scenarios,
    )

    from gated_semantic_cache.embeddings.backends import make_openai_embedder

    embedder = make_openai_embedder(model=model)
    _cache: dict[str, list[float]] = {}

    def embed(text: str) -> list[float]:
        if text not in _cache:
            _cache[text] = embedder(text)
        return _cache[text]

    baseline_rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        seed_vec = embed(scenario.cached_query)
        for test in scenario.tests:
            sim = _cosine(seed_vec, embed(test.query))
            actual_hit = sim >= baseline_threshold
            baseline_rows.append(
                {
                    "scenario": scenario.scenario,
                    "cached_query": scenario.cached_query,
                    "query": test.query,
                    "category": _category_of(test.note),
                    "expected_cache_hit": test.cache_hit,
                    "actual_cache_hit": actual_hit,
                    "passed": actual_hit is test.cache_hit,
                    "cosine": round(sim, 4),
                    "note": test.note,
                }
            )

    def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
        overall = Confusion()
        by_cat: dict[str, Confusion] = {}
        for r in rows:
            cat = r["category"]
            overall.add(r["expected_cache_hit"], r["actual_cache_hit"])
            by_cat.setdefault(cat, Confusion()).add(r["expected_cache_hit"], r["actual_cache_hit"])
        return {
            "overall": overall.to_dict(),
            "by_category": {k: v.to_dict() for k, v in sorted(by_cat.items())},
        }

    design_rows = [
        {
            "scenario": row.scenario,
            "cached_query": row.cached_query,
            "query": row.query,
            "category": _category_of(row.note),
            "expected_cache_hit": row.expected_cache_hit,
            "actual_cache_hit": row.actual_cache_hit,
            "passed": row.passed,
            "source": row.source,
            "routing_label": row.routing_label,
            "routing_confidence": row.routing_confidence,
            "top_candidate_similarity": row.top_candidate_similarity,
            "neighbor_judge_invoked": row.neighbor_judge_invoked,
            "reject_reason": row.semantic_post_ann_reject_reason,
            "note": row.note,
        }
        for row in design_report.rows
    ]

    return {
        "name": "ecommerce_adversarial_eval",
        "suite": suite,
        "model": model,
        "design_threshold": design_threshold,
        "baseline_threshold": baseline_threshold,
        "total_candidates": len(design_rows),
        "design": {"metrics": aggregate(design_rows), "rows": design_rows},
        "baseline_cosine_only": {"metrics": aggregate(baseline_rows), "rows": baseline_rows},
    }


def _fmt(conf: dict[str, Any]) -> str:
    tpr = conf["recall_tpr"]
    fpr = conf["false_reuse_fpr"]
    tpr_s = "  n/a" if tpr is None else f"{tpr:5.2f}"
    fpr_s = "  n/a" if fpr is None else f"{fpr:5.2f}"
    return f"TPR={tpr_s}  FPR(false-reuse)={fpr_s}  [tp={conf['tp']} fn={conf['fn']} fp={conf['fp']} tn={conf['tn']}]"


def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="E-commerce adversarial cache eval: design vs cosine-only baseline")
    parser.add_argument("--design-threshold", type=float, default=0.86)
    parser.add_argument("--baseline-threshold", type=float, default=0.85)
    parser.add_argument("--suite", choices=sorted(SUITES), default="core53")
    parser.add_argument("--report-json", type=str, default=None)
    args = parser.parse_args()

    try:
        from gated_semantic_cache.cli import _load_dotenv_files

        _load_dotenv_files()
    except Exception:
        pass

    report = run_ecommerce_comparison(
        design_threshold=args.design_threshold,
        baseline_threshold=args.baseline_threshold,
        suite=args.suite,
    )

    print(f"\n=== E-commerce adversarial cache eval [{report['suite']}] ({report['total_candidates']} candidates) ===")
    print(f"model={report['model']}  design_thresh={report['design_threshold']}  baseline_thresh={report['baseline_threshold']}\n")
    print("DESIGN (full pipeline):")
    print("  overall  ", _fmt(report["design"]["metrics"]["overall"]))
    for cat, conf in report["design"]["metrics"]["by_category"].items():
        print(f"    {cat:<16}", _fmt(conf))
    print("\nBASELINE (cosine-only, LiteLLM/Redis-style):")
    print("  overall  ", _fmt(report["baseline_cosine_only"]["metrics"]["overall"]))
    for cat, conf in report["baseline_cosine_only"]["metrics"]["by_category"].items():
        print(f"    {cat:<16}", _fmt(conf))

    if args.report_json:
        with open(args.report_json, "w") as fh:
            json.dump(report, fh, indent=2)
        print(f"\nWrote report to {args.report_json}")


if __name__ == "__main__":
    main()
