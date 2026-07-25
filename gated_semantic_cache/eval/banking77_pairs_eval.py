"""Banking77 paraphrase benchmark for semantic cache precision/recall.

Real online-banking customer queries (PolyAI Banking77). Seed/probe pairs are
sampled from the corpus; expected reuse labels come from an LLM equivalence
classifier (default) or legacy same-intent proxy (--label-mode intent).
"""

from __future__ import annotations

import csv
import json
import os
import random
import urllib.request
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from gated_semantic_cache.eval.cache_hit_metrics import CacheHitMetrics, compute_cache_hit_metrics
from gated_semantic_cache.eval.report_paths import portable_report_path
from gated_semantic_cache.eval.quora_pairs_eval import (
    RoutePolicy,
    _is_cache_hit,
    _routing_blocked,
    _semantic_ok_router,
    _vector_only_lookup,
)
from gated_semantic_cache.eval.reuse_equivalence_labeler import (
    LabelMode,
    ReuseEquivalenceLabel,
    default_labels_cache_path,
    label_pairs_with_cache,
    make_reuse_equivalence_labeler_from_env,
)
from gated_semantic_cache.models.context import DEFAULT_SEMANTIC_LOW_WATERMARK, RequestContext

_DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "banking77"
_DEFAULT_TRAIN_PATH = _DEFAULT_DATA_DIR / "train.json"
_DEFAULT_TEST_PATH = _DEFAULT_DATA_DIR / "test.json"
_BANKING77_CSV_URLS = {
    "train": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv",
    "test": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv",
}


@dataclass(frozen=True, slots=True)
class Banking77Utterance:
    text: str
    label: int
    intent: str


@dataclass(frozen=True, slots=True)
class Banking77Pair:
    pair_id: str
    seed_query: str
    probe_query: str
    seed_intent: str
    probe_intent: str
    same_intent: bool


@dataclass(frozen=True, slots=True)
class Banking77PairEvalRow:
    pair_id: str
    seed_query: str
    probe_query: str
    seed_intent: str
    probe_intent: str
    same_intent: bool
    llm_reuse_equivalent: bool | None
    llm_label_reason: str | None
    expected_cache_hit: bool
    actual_cache_hit: bool
    passed: bool
    source: str
    routing_label: str | None
    routing_confidence: float | None
    routing_blocked: bool
    top_candidate_similarity: float | None
    rejected_reasons: list[str]
    semantic_post_ann_reject_reason: str | None
    semantic_facet_conflict_reason: str | None
    semantic_constraint_risk_reason: str | None
    neighbor_judge_invoked: bool


@dataclass(frozen=True, slots=True)
class Banking77PairEvalReport:
    dataset_path: str
    model: str
    semantic_threshold: float
    semantic_low_watermark: float
    route_policy: RoutePolicy
    limit: int | None
    seed: int
    balanced: bool
    label_mode: LabelMode
    labeler_model: str | None
    labels_cache_path: str | None
    intent_label_agreement: float | None
    metrics: CacheHitMetrics
    rows: list[Banking77PairEvalRow]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_path": self.dataset_path,
            "model": self.model,
            "semantic_threshold": self.semantic_threshold,
            "semantic_low_watermark": self.semantic_low_watermark,
            "route_policy": self.route_policy,
            "limit": self.limit,
            "seed": self.seed,
            "balanced": self.balanced,
            "label_mode": self.label_mode,
            "labeler_model": self.labeler_model,
            "labels_cache_path": self.labels_cache_path,
            "intent_label_agreement": self.intent_label_agreement,
            "metrics": self.metrics.to_dict(),
            "rows": [asdict(row) for row in self.rows],
        }


def default_banking77_dataset_path(*, split: str = "train") -> Path:
    if split == "test":
        return _DEFAULT_TEST_PATH
    return _DEFAULT_TRAIN_PATH


def default_banking77_reports_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "docs" / "banking77_pairs_eval"


def default_banking77_report_path(
    *,
    limit: int | None,
    seed: int,
    judge_enabled: bool,
    route_policy: RoutePolicy,
    semantic_threshold: float,
    split: str = "train",
    label_mode: LabelMode = "llm",
    run_at: datetime | None = None,
) -> Path:
    stamp = (run_at or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    limit_part = str(limit) if limit is not None else "all"
    if route_policy == "vector_only":
        judge_part = "vector-only"
    else:
        judge_part = "judge-on" if judge_enabled else "no-judge"
    threshold_part = f"thresh{semantic_threshold:.2f}".replace(".", "p")
    label_part = "llm-labels" if label_mode == "llm" else "intent-labels"
    filename = (
        f"banking77_{split}_{label_part}_limit{limit_part}_seed{seed}_"
        f"{judge_part}_{route_policy}_{threshold_part}_{stamp}.json"
    )
    return default_banking77_reports_dir() / filename


def write_banking77_pair_report(
    report: Banking77PairEvalReport,
    path: Path | str,
    *,
    judge_enabled: bool,
    run_at: datetime | None = None,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = report.to_dict()
    if report.label_mode == "llm":
        label_note = (
            "expected_cache_hit comes from LLM reuse-equivalence labels (cached answer ground truth), "
            "not Banking77 intent tags."
        )
    else:
        label_note = (
            "expected_cache_hit=True when seed and probe share a Banking77 intent; "
            "False for cross-intent pairs (legacy proxy)."
        )
    payload["eval_metadata"] = {
        "judge_enabled": judge_enabled,
        "balanced": report.balanced,
        "run_at": (run_at or datetime.now(timezone.utc)).isoformat(),
        "report_path": str(output),
        "label_note": label_note,
    }
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output


def load_banking77_pair_report(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _parse_banking77_csv(text: str) -> list[Banking77Utterance]:
    """Parse PolyAI Banking77 CSV (columns: text, category)."""
    reader = csv.DictReader(text.splitlines())
    if reader.fieldnames is None:
        return []

    def _cell(row: dict[str, str | None], *names: str) -> str:
        for name in names:
            if name in row and row[name]:
                return str(row[name]).strip()
        return ""

    rows = [{key.strip(): (value or "") for key, value in row.items()} for row in reader]
    intents = sorted({row["category"] for row in rows if row.get("category")})
    intent_to_label = {intent: index for index, intent in enumerate(intents)}

    utterances: list[Banking77Utterance] = []
    for row in rows:
        query = _cell(row, "text")
        intent = _cell(row, "category")
        if not query or not intent:
            continue
        utterances.append(
            Banking77Utterance(
                text=query,
                label=intent_to_label[intent],
                intent=intent,
            )
        )
    return utterances


def download_banking77_split(*, split: str = "train", dest: Path | str | None = None) -> Path:
    """Download Banking77 from the PolyAI public GitHub CSV and cache as local JSON."""
    if split not in _BANKING77_CSV_URLS:
        raise ValueError(f"Unknown Banking77 split: {split}")

    output = Path(dest) if dest is not None else default_banking77_dataset_path(split=split)
    output.parent.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(_BANKING77_CSV_URLS[split], timeout=60) as response:
        csv_text = response.read().decode("utf-8")

    utterances = _parse_banking77_csv(csv_text)
    rows = [
        {"text": utterance.text, "label": utterance.label, "intent": utterance.intent}
        for utterance in utterances
    ]
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return output


def load_banking77_utterances(path: Path | str | None = None) -> list[Banking77Utterance]:
    dataset_path = Path(path) if path is not None else default_banking77_dataset_path()
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Banking77 dataset not found at {dataset_path}. "
            f"Run: gated-semantic-cache eval banking77-pairs --download"
        )

    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected JSON array in {dataset_path}")

    utterances: list[Banking77Utterance] = []
    for row in payload:
        utterances.append(
            Banking77Utterance(
                text=str(row["text"]).strip(),
                label=int(row["label"]),
                intent=str(row.get("intent") or row["label"]),
            )
        )
    return utterances


def _group_by_intent(utterances: list[Banking77Utterance]) -> dict[int, list[Banking77Utterance]]:
    grouped: dict[int, list[Banking77Utterance]] = defaultdict(list)
    for utterance in utterances:
        grouped[utterance.label].append(utterance)
    return dict(grouped)


def sample_banking77_pairs(
    utterances: list[Banking77Utterance],
    *,
    limit: int | None = None,
    seed: int = 42,
    balanced: bool = True,
) -> list[Banking77Pair]:
    """Sample seed/probe pairs from Banking77 utterances."""
    grouped = _group_by_intent(utterances)
    positive_intents = [label for label, rows in grouped.items() if len(rows) >= 2]
    all_labels = list(grouped.keys())

    if len(positive_intents) < 1:
        raise ValueError("Need at least one intent with two or more utterances for positive pairs")
    if len(all_labels) < 2:
        raise ValueError("Need at least two intents for negative pairs")

    rng = random.Random(seed)

    if balanced:
        per_side = min(len(positive_intents), len(all_labels) * (len(all_labels) - 1) // 2)
        if limit is not None:
            per_side = min(per_side, limit // 2)
        if per_side < 1:
            raise ValueError("limit too small for balanced Banking77 sampling")

        positives: list[Banking77Pair] = []
        for index in range(per_side):
            label = rng.choice(positive_intents)
            a, b = rng.sample(grouped[label], 2)
            intent = a.intent
            positives.append(
                Banking77Pair(
                    pair_id=f"pos_{intent}_{index}",
                    seed_query=a.text,
                    probe_query=b.text,
                    seed_intent=intent,
                    probe_intent=intent,
                    same_intent=True,
                )
            )

        negatives: list[Banking77Pair] = []
        for index in range(per_side):
            label_a, label_b = rng.sample(all_labels, 2)
            a = rng.choice(grouped[label_a])
            b = rng.choice(grouped[label_b])
            negatives.append(
                Banking77Pair(
                    pair_id=f"neg_{a.intent}_vs_{b.intent}_{index}",
                    seed_query=a.text,
                    probe_query=b.text,
                    seed_intent=a.intent,
                    probe_intent=b.intent,
                    same_intent=False,
                )
            )

        pairs = positives + negatives
        rng.shuffle(pairs)
        if limit is not None:
            pairs = pairs[:limit]
        return pairs

    max_pairs = len(utterances) // 2
    target = limit if limit is not None else max_pairs
    target = min(target, max_pairs)
    if target < 1:
        raise ValueError("Not enough utterances to sample pairs")

    pairs: list[Banking77Pair] = []
    for index in range(target):
        if rng.random() < 0.5 and positive_intents:
            label = rng.choice(positive_intents)
            a, b = rng.sample(grouped[label], 2)
            pairs.append(
                Banking77Pair(
                    pair_id=f"mix_pos_{a.intent}_{index}",
                    seed_query=a.text,
                    probe_query=b.text,
                    seed_intent=a.intent,
                    probe_intent=a.intent,
                    same_intent=True,
                )
            )
        else:
            label_a, label_b = rng.sample(all_labels, 2)
            a = rng.choice(grouped[label_a])
            b = rng.choice(grouped[label_b])
            pairs.append(
                Banking77Pair(
                    pair_id=f"mix_neg_{a.intent}_vs_{b.intent}_{index}",
                    seed_query=a.text,
                    probe_query=b.text,
                    seed_intent=a.intent,
                    probe_intent=b.intent,
                    same_intent=False,
                )
            )
    return pairs


def load_banking77_pairs(
    path: Path | str | None = None,
    *,
    limit: int | None = None,
    seed: int = 42,
    balanced: bool = True,
) -> list[Banking77Pair]:
    utterances = load_banking77_utterances(path)
    return sample_banking77_pairs(utterances, limit=limit, seed=seed, balanced=balanced)


def _intent_label_agreement(pairs: list[Banking77Pair], labels: dict[str, ReuseEquivalenceLabel]) -> float | None:
    if not labels:
        return None
    agreed = 0
    for pair in pairs:
        label = labels.get(pair.pair_id)
        if label is None:
            continue
        if label.reuse_equivalent is pair.same_intent:
            agreed += 1
    return round(agreed / len(pairs), 4) if pairs else None


def _resolve_expected_hit(
    pair: Banking77Pair,
    *,
    label_mode: LabelMode,
    llm_labels: dict[str, ReuseEquivalenceLabel],
) -> tuple[bool, bool | None, str | None]:
    if label_mode == "intent":
        return pair.same_intent, None, None
    label = llm_labels[pair.pair_id]
    return label.reuse_equivalent, label.reuse_equivalent, label.reason


def run_banking77_pairs_eval(
    *,
    dataset_path: Path | str | None = None,
    limit: int | None = 200,
    seed: int = 42,
    balanced: bool = True,
    split: str = "train",
    label_mode: LabelMode = "llm",
    labels_cache_path: Path | str | None = None,
    refresh_labels: bool = False,
    label_only: bool = False,
    equivalence_labeler: Callable[[str, str], ReuseEquivalenceLabel] | None = None,
    semantic_threshold: float | None = None,
    semantic_low_watermark: float | None = None,
    openai_model: str | None = None,
    route_policy: RoutePolicy = "semantic_ok",
    neighbor_judge: Any | None = None,
    progress_every: int = 25,
    label_progress_every: int = 10,
) -> Banking77PairEvalReport:
    from gated_semantic_cache.cli import build_pipeline

    path = Path(dataset_path) if dataset_path is not None else default_banking77_dataset_path(split=split)
    pairs = load_banking77_pairs(path, limit=limit, seed=seed, balanced=balanced)

    llm_labels: dict[str, ReuseEquivalenceLabel] = {}
    labels_path: Path | None = None
    labeler_model: str | None = None

    if label_mode == "llm":
        labels_path = Path(labels_cache_path) if labels_cache_path else default_labels_cache_path(
            split=split, seed=seed, limit=limit
        )
        labeler = equivalence_labeler or make_reuse_equivalence_labeler_from_env()
        llm_labels = label_pairs_with_cache(
            pairs,
            labeler=labeler,
            cache_path=labels_path,
            seed=seed,
            limit=limit,
            split=split,
            refresh=refresh_labels,
            progress_every=label_progress_every,
        )
        if llm_labels:
            labeler_model = next(iter(llm_labels.values())).labeler_model
        if label_only:
            reuse_true = sum(1 for label in llm_labels.values() if label.reuse_equivalent)
            print(
                json.dumps(
                    {
                        "label_only": True,
                        "labels_cache_path": str(labels_path),
                        "total_pairs": len(pairs),
                        "llm_reuse_equivalent": reuse_true,
                        "llm_reuse_not_equivalent": len(pairs) - reuse_true,
                        "intent_agreement": _intent_label_agreement(pairs, llm_labels),
                        "labeler_model": labeler_model,
                    },
                    indent=2,
                )
            )
            return Banking77PairEvalReport(
                dataset_path=portable_report_path(path),
                model=openai_model or os.environ.get("OPENAI_MODEL", "text-embedding-3-small"),
                semantic_threshold=float(os.environ.get("SEMANTIC_THRESHOLD", "0.86")),
                semantic_low_watermark=float(os.environ.get("SEMANTIC_LOW_WATERMARK", str(DEFAULT_SEMANTIC_LOW_WATERMARK))),
                route_policy=route_policy,
                limit=limit,
                seed=seed,
                balanced=balanced,
                label_mode=label_mode,
                labeler_model=labeler_model,
                labels_cache_path=str(labels_path),
                intent_label_agreement=_intent_label_agreement(pairs, llm_labels),
                metrics=compute_cache_hit_metrics(expected_hits=[], actual_hits=[]),
                rows=[],
            )

    threshold = semantic_threshold if semantic_threshold is not None else float(os.environ.get("SEMANTIC_THRESHOLD", "0.86"))
    low_watermark = (
        semantic_low_watermark
        if semantic_low_watermark is not None
        else float(os.environ.get("SEMANTIC_LOW_WATERMARK", str(DEFAULT_SEMANTIC_LOW_WATERMARK)))
    )
    model = openai_model or os.environ.get("OPENAI_MODEL", "text-embedding-3-small")
    context = RequestContext(semantic_threshold=threshold, semantic_low_watermark=low_watermark)

    effective_judge = None if route_policy == "vector_only" else neighbor_judge
    rows: list[Banking77PairEvalRow] = []

    for index, pair in enumerate(pairs, start=1):
        expected_hit, llm_equiv, llm_reason = _resolve_expected_hit(
            pair, label_mode=label_mode, llm_labels=llm_labels
        )

        pipeline = build_pipeline(openai_model=model, embed_cache=True, neighbor_judge=effective_judge)
        if route_policy in {"semantic_ok", "vector_only"}:
            pipeline.router.predict = _semantic_ok_router  # type: ignore[method-assign]

        pipeline.answer_query(pair.seed_query, context, _seed_answer)
        if route_policy == "vector_only":
            response = _vector_only_lookup(pipeline, pair.probe_query, context)
        else:
            response = pipeline.lookup_query(pair.probe_query, context)

        trace = response.trace
        actual_hit = _is_cache_hit(response.source)
        rows.append(
            Banking77PairEvalRow(
                pair_id=pair.pair_id,
                seed_query=pair.seed_query,
                probe_query=pair.probe_query,
                seed_intent=pair.seed_intent,
                probe_intent=pair.probe_intent,
                same_intent=pair.same_intent,
                llm_reuse_equivalent=llm_equiv,
                llm_label_reason=llm_reason,
                expected_cache_hit=expected_hit,
                actual_cache_hit=actual_hit,
                passed=actual_hit is expected_hit,
                source=response.source,
                routing_label=trace.routing_label,
                routing_confidence=trace.routing_confidence,
                routing_blocked=_routing_blocked(response.source, trace),
                top_candidate_similarity=trace.top_candidate_similarity,
                rejected_reasons=list(trace.rejected_reasons),
                semantic_post_ann_reject_reason=trace.semantic_post_ann_reject_reason,
                semantic_facet_conflict_reason=trace.semantic_facet_conflict_reason,
                semantic_constraint_risk_reason=trace.semantic_constraint_risk_reason,
                neighbor_judge_invoked=trace.neighbor_judge_invoked,
            )
        )
        if progress_every > 0 and index % progress_every == 0:
            print(f"banking77-pairs-eval: processed {index}/{len(pairs)}", flush=True)

    metrics = compute_cache_hit_metrics(
        expected_hits=[row.expected_cache_hit for row in rows],
        actual_hits=[row.actual_cache_hit for row in rows],
        routing_blocked=[row.routing_blocked for row in rows],
    )
    return Banking77PairEvalReport(
        dataset_path=portable_report_path(path),
        model=model,
        semantic_threshold=threshold,
        semantic_low_watermark=low_watermark,
        route_policy=route_policy,
        limit=limit,
        seed=seed,
        balanced=balanced,
        label_mode=label_mode,
        labeler_model=labeler_model,
        labels_cache_path=str(labels_path) if labels_path else None,
        intent_label_agreement=_intent_label_agreement(pairs, llm_labels) if llm_labels else None,
        metrics=metrics,
        rows=rows,
    )


def _seed_answer(query: str, _context: RequestContext) -> dict[str, Any]:
    return {"answer": f"seed:{query}", "success": True}
