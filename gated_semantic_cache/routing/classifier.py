from __future__ import annotations

import pickle
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from gated_semantic_cache.routing.features import (
    CHALLENGE_DISPUTE_RE,
    PHI_REGULATORY_RE,
    EngineeredFeatureTransformer,
    normalize_query_text,
)
from gated_semantic_cache.routing.labels import RoutingLabel, parse_routing_label


@dataclass(slots=True)
class RoutingPrediction:
    label: RoutingLabel
    confidence: float
    probabilities: dict[RoutingLabel, float]


def _build_feature_union() -> FeatureUnion:
    return FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    preprocessor=normalize_query_text,
                    ngram_range=(1, 2),
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    preprocessor=normalize_query_text,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                ),
            ),
            (
                "engineered",
                Pipeline(
                    steps=[
                        ("extract", EngineeredFeatureTransformer()),
                        ("vectorize", DictVectorizer()),
                    ]
                ),
            ),
        ]
    )


def build_training_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("features", _build_feature_union()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1500,
                    class_weight="balanced",
                ),
            ),
        ]
    )


class RoutingClassifier:
    def __init__(self, pipeline: Pipeline | None = None) -> None:
        self.pipeline = pipeline or build_training_pipeline()

    def fit(self, queries: list[str], labels: list[str | RoutingLabel]) -> "RoutingClassifier":
        target = [parse_routing_label(label).value for label in labels]
        self.pipeline.fit(queries, target)
        return self

    def predict(self, query: str) -> RoutingPrediction:
        # These high-risk, high-precision cues are policy boundaries rather than
        # probabilistic hints. Keep them deterministic even if nearby training
        # examples shift the fitted classifier decision.
        if CHALLENGE_DISPUTE_RE.search(query) or PHI_REGULATORY_RE.search(query):
            return RoutingPrediction(
                label=RoutingLabel.SKIP_CACHE,
                confidence=1.0,
                probabilities={RoutingLabel.SKIP_CACHE: 1.0},
            )

        label_raw = self.pipeline.predict([query])[0]
        probabilities_raw = self.pipeline.predict_proba([query])[0]
        classifier = self.pipeline.named_steps["classifier"]
        classes = [RoutingLabel(value) for value in classifier.classes_]
        probabilities = {label: float(score) for label, score in zip(classes, probabilities_raw, strict=True)}
        prediction = RoutingLabel(label_raw)
        return RoutingPrediction(
            label=prediction,
            confidence=max(probabilities.values()),
            probabilities=probabilities,
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(pickle.dumps(self.pipeline))

    @classmethod
    def load(cls, path: str | Path) -> "RoutingClassifier":
        pipeline = pickle.loads(Path(path).read_bytes())
        if not isinstance(pipeline, Pipeline):
            raise TypeError("Serialized routing classifier did not contain a sklearn Pipeline")
        return cls(pipeline=pipeline)

    def predict_many(self, queries: list[str]) -> list[RoutingPrediction]:
        return [self.predict(query) for query in queries]


def train_default_classifier(examples: list[Any]) -> RoutingClassifier:
    classifier = RoutingClassifier()
    classifier.fit(
        [example.query for example in examples],
        [example.label for example in examples],
    )
    return classifier


@lru_cache(maxsize=1)
def default_routing_classifier() -> RoutingClassifier:
    """Return the process-wide default router for serving paths.

    Explicit training remains available via ``train_default_classifier`` for evals,
    benchmarks, and serialization tests. Serving code should reuse this cached model
    instead of fitting the same deterministic router on every cache open.
    """

    from gated_semantic_cache.eval.datasets import build_routing_dataset

    return train_default_classifier(build_routing_dataset())
