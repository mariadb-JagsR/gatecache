"""LLM ground-truth labels for whether two queries may share one cached answer."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from gated_semantic_cache.serving.llm_judge import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_LOCAL_JUDGE_MODEL,
    _decision_is_valid,
    _parse_decision,
    invoke_judge_model_resilient,
)

LabelMode = Literal["llm", "intent"]

_BANKING_EQUIVALENCE_SYSTEM = (
    "You evaluate whether two banking customer-support queries can safely share one cached FAQ answer. "
    "Return only compact JSON: {\"reuse\": bool, \"reason\": \"short_snake_case\"}. "
    "Keep reason under 40 characters. "
    "Set reuse=true for paraphrases, how-to variants, and policy FAQ rewordings that need the same answer. "
    "Set reuse=false for different actions, scopes, identifiers, amounts, negation flips, or freshness checks. "
    "When uncertain about customer harm from wrong reuse, set reuse=false."
)

_BANKING_EQUIVALENCE_FEWSHOT = (
    "Examples:\n"
    'Cached: "how to track the card you sent" | New: "Is it possible to track the card you sent me?" '
    '-> {"reuse": true, "reason": "paraphrase"}\n'
    'Cached: "Why was my card payment declined?" | New: "My card payment was declined but I have money." '
    '-> {"reuse": true, "reason": "same_issue_paraphrase"}\n'
    'Cached: "How do I activate my card?" | New: "Can you help me activate my new card?" '
    '-> {"reuse": true, "reason": "how_to_paraphrase"}\n'
    'Cached: "How do I cancel a transfer?" | New: "How do I make a transfer?" '
    '-> {"reuse": false, "reason": "opposite_action"}\n'
    'Cached: "What is my account balance?" | New: "What is my credit card limit?" '
    '-> {"reuse": false, "reason": "different_request"}\n\n'
)


@dataclass(frozen=True, slots=True)
class ReuseEquivalenceLabel:
    reuse_equivalent: bool
    reason: str
    labeler_model: str


@dataclass(frozen=True, slots=True)
class ReuseEquivalenceLabelCache:
    version: int
    labeler_model: str
    seed: int
    limit: int | None
    split: str
    labeled_at: str
    pairs: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_labels_cache_path(*, split: str, seed: int, limit: int | None) -> Path:
    limit_part = str(limit) if limit is not None else "all"
    return (
        Path(__file__).resolve().parents[2]
        / "data"
        / "banking77"
        / "labels"
        / f"{split}_seed{seed}_limit{limit_part}.json"
    )


def _resolve_labeler_model(*, local: bool) -> str:
    explicit = os.environ.get("SEMANTIC_CACHE_LABELER_MODEL", "").strip()
    if explicit:
        return explicit
    explicit_judge = os.environ.get("SEMANTIC_CACHE_JUDGE_MODEL", "").strip()
    if explicit_judge:
        return explicit_judge
    return DEFAULT_LOCAL_JUDGE_MODEL if local else DEFAULT_JUDGE_MODEL


def _labeler_prefers_responses_api() -> bool:
    return os.environ.get("SEMANTIC_CACHE_LABELER_USE_RESPONSES_API", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _equivalence_prompt(*, seed_query: str, probe_query: str) -> str:
    return "".join(
        [
            _BANKING_EQUIVALENCE_FEWSHOT,
            f"Cached query: {seed_query}\n",
            f"New query: {probe_query}\n",
            'JSON only: {"reuse": true|false, "reason": "short_snake_case"}',
        ]
    )


def make_reuse_equivalence_labeler(
    *,
    api_key: str | None = None,
    model: str | None = None,
    timeout_seconds: float | None = None,
    base_url: str | None = None,
) -> Callable[[str, str], ReuseEquivalenceLabel]:
    """Build a callable that labels query-pair cache equivalence via LLM."""
    from gated_semantic_cache.serving.llm_judge import DEFAULT_JUDGE_TIMEOUT_SECONDS

    resolved_base = base_url or os.environ.get("SEMANTIC_CACHE_JUDGE_BASE_URL", "").strip() or None
    local = bool(resolved_base)
    resolved_model = model or _resolve_labeler_model(local=local)
    key = (
        api_key
        or os.environ.get("SEMANTIC_CACHE_JUDGE_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ("ollama" if resolved_base else None)
    )
    if not key:
        raise RuntimeError(
            "LLM labeler requires OPENAI_API_KEY or SEMANTIC_CACHE_JUDGE_BASE_URL for a local OpenAI-compatible server."
        )

    from openai import OpenAI

    timeout = timeout_seconds if timeout_seconds is not None else float(
        os.environ.get("SEMANTIC_CACHE_JUDGE_TIMEOUT_SECONDS", str(DEFAULT_JUDGE_TIMEOUT_SECONDS))
    )
    client_kwargs: dict[str, Any] = {"api_key": key, "timeout": timeout}
    if resolved_base:
        client_kwargs["base_url"] = resolved_base
    client = OpenAI(**client_kwargs)
    reasoning_effort = os.environ.get("SEMANTIC_CACHE_JUDGE_REASONING_EFFORT", "low")

    def label(seed_query: str, probe_query: str) -> ReuseEquivalenceLabel:
        user_prompt = _equivalence_prompt(seed_query=seed_query, probe_query=probe_query)
        try:
            response = invoke_judge_model_resilient(
                client,
                model=resolved_model,
                system_prompt=_BANKING_EQUIVALENCE_SYSTEM,
                user_prompt=user_prompt,
                reasoning_effort=reasoning_effort,
                prefer_responses_api=_labeler_prefers_responses_api(),
                max_attempts=2,
            )
        except Exception:
            return ReuseEquivalenceLabel(
                reuse_equivalent=False,
                reason="labeler_error",
                labeler_model=resolved_model,
            )
        decision = _parse_decision(response.content)
        if not _decision_is_valid(decision):
            return ReuseEquivalenceLabel(
                reuse_equivalent=False,
                reason="labeler_invalid_response",
                labeler_model=resolved_model,
            )
        reuse = decision.get("reuse") is True
        reason = str(decision.get("reason") or ("equivalent" if reuse else "not_equivalent")).strip()
        return ReuseEquivalenceLabel(
            reuse_equivalent=reuse,
            reason=reason[:80],
            labeler_model=resolved_model,
        )

    return label


def make_reuse_equivalence_labeler_from_env() -> Callable[[str, str], ReuseEquivalenceLabel]:
    return make_reuse_equivalence_labeler()


def load_equivalence_label_cache(path: Path | str) -> ReuseEquivalenceLabelCache:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return ReuseEquivalenceLabelCache(
        version=int(payload.get("version", 1)),
        labeler_model=str(payload.get("labeler_model", "")),
        seed=int(payload.get("seed", 0)),
        limit=payload.get("limit"),
        split=str(payload.get("split", "train")),
        labeled_at=str(payload.get("labeled_at", "")),
        pairs=dict(payload.get("pairs") or {}),
    )


def save_equivalence_label_cache(cache: ReuseEquivalenceLabelCache, path: Path | str) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(cache.to_dict(), indent=2), encoding="utf-8")
    return output


def label_pairs_with_cache(
    pairs: list[Any],
    *,
    labeler: Callable[[str, str], ReuseEquivalenceLabel],
    cache_path: Path | str,
    seed: int,
    limit: int | None,
    split: str,
    refresh: bool = False,
    progress_every: int = 10,
) -> dict[str, ReuseEquivalenceLabel]:
    """Label seed/probe pairs; read/write JSON cache keyed by pair_id."""
    path = Path(cache_path)
    cached: dict[str, ReuseEquivalenceLabel] = {}
    labeler_model = ""
    pairs_payload: dict[str, dict[str, Any]] = {}

    if path.is_file() and not refresh:
        existing = load_equivalence_label_cache(path)
        labeler_model = existing.labeler_model
        for pair_id, row in existing.pairs.items():
            cached[pair_id] = ReuseEquivalenceLabel(
                reuse_equivalent=bool(row["reuse_equivalent"]),
                reason=str(row.get("reason") or ""),
                labeler_model=str(row.get("labeler_model") or existing.labeler_model),
            )
        pairs_payload = dict(existing.pairs)

    labeled_count = 0
    for index, pair in enumerate(pairs, start=1):
        pair_id = pair.pair_id
        if pair_id in cached:
            seed_text = pairs_payload[pair_id].get("seed_query")
            probe_text = pairs_payload[pair_id].get("probe_query")
            reason = str(pairs_payload[pair_id].get("reason") or "")
            if (
                not refresh
                and seed_text == pair.seed_query
                and probe_text == pair.probe_query
                and reason not in {"labeler_invalid_response", "labeler_error"}
            ):
                continue

        label = labeler(pair.seed_query, pair.probe_query)
        if not labeler_model:
            labeler_model = label.labeler_model
        cached[pair_id] = label
        pairs_payload[pair_id] = {
            "seed_query": pair.seed_query,
            "probe_query": pair.probe_query,
            "seed_intent": pair.seed_intent,
            "probe_intent": pair.probe_intent,
            "same_intent": pair.same_intent,
            "reuse_equivalent": label.reuse_equivalent,
            "reason": label.reason,
            "labeler_model": label.labeler_model,
        }
        labeled_count += 1
        if progress_every > 0 and labeled_count % progress_every == 0:
            print(f"banking77-labeler: labeled {labeled_count} new pairs", flush=True)

    if labeled_count > 0 or not path.is_file():
        save_equivalence_label_cache(
            ReuseEquivalenceLabelCache(
                version=1,
                labeler_model=labeler_model or "unknown",
                seed=seed,
                limit=limit,
                split=split,
                labeled_at=datetime.now(timezone.utc).isoformat(),
                pairs=pairs_payload,
            ),
            path,
        )
        if labeled_count:
            print(f"banking77-labeler: saved {len(pairs_payload)} labels to {path}", flush=True)

    return cached
