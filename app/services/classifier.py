"""Memuat dan menjalankan model klasifikasi intent (Main Quest).

Artefak model (models/intent_clf.joblib) dibuat oleh scripts/train_intent.py
atau notebooks/02_model_training_comparison.ipynb dan berisi dict:
    {"pipeline": sklearn Pipeline, "labels": [...], "meta": {...}}
Pipeline menerima teks yang SUDAH dipreprocess dengan normalize_text().
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib

from app.services.preprocess import normalize_text

log = logging.getLogger(__name__)


@dataclass
class IntentPrediction:
    intent: str
    confidence: float
    probabilities: dict[str, float]


class IntentClassifier:
    def __init__(self, model_path: Path):
        artifact = joblib.load(model_path)
        self.pipeline = artifact["pipeline"]
        self.labels = list(self.pipeline.classes_)
        self.meta = artifact.get("meta", {})
        log.info("Intent model dimuat: %s (%s)", model_path.name, self.meta.get("model_name"))

    def predict(self, text: str) -> IntentPrediction:
        clean = normalize_text(text)
        probs = self.pipeline.predict_proba([clean])[0]
        ranked = sorted(zip(self.labels, probs), key=lambda x: x[1], reverse=True)
        intent, conf = ranked[0]
        return IntentPrediction(
            intent=str(intent),
            confidence=round(float(conf), 4),
            probabilities={str(k): round(float(v), 4) for k, v in ranked},
        )
