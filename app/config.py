"""Konfigurasi layanan Gen AI, dibaca dari environment / file .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent  # root repo
load_dotenv(BASE_DIR / ".env")

INTENTS = ["tanya_produk", "pemesanan", "keluhan", "lainnya"]

# 7 wilayah yang dipakai tim DS dan backend (utils/region.js)
WILAYAH = [
    "D.I. Yogyakarta", "Jawa Non-DIY", "Sumatera", "Kalimantan",
    "Sulawesi", "Bali & Nusa Tenggara", "Maluku & Papua",
]


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    llm_timeout_seconds: float = field(default_factory=lambda: _float("LLM_TIMEOUT_SECONDS", 15))
    llm_temperature: float = field(default_factory=lambda: _float("LLM_TEMPERATURE", 0.3))

    # rahasia bersama antara backend Express dan layanan ini (header X-API-Key)
    service_api_key: str = field(default_factory=lambda: os.getenv("SERVICE_API_KEY", ""))

    confidence_threshold: float = field(default_factory=lambda: _float("CONFIDENCE_THRESHOLD", 0.5))
    owner_wa_number: str = field(default_factory=lambda: os.getenv("OWNER_WA_NUMBER", ""))

    # RAG
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
    )
    retriever_backend: str = field(default_factory=lambda: os.getenv("RETRIEVER_BACKEND", "auto"))  # auto(=hybrid, fallback tfidf)|hybrid|chroma|tfidf
    retriever_top_k: int = field(default_factory=lambda: int(os.getenv("RETRIEVER_TOP_K", "4")))

    max_message_chars: int = 500

    model_path: Path = BASE_DIR / "models" / "intent_clf.joblib"
    kb_path: Path = BASE_DIR / "data" / "processed" / "kb_chunks.jsonl"
    sales_history_path: Path = BASE_DIR / "data" / "processed" / "sales_history.json"
    vectorstore_dir: Path = BASE_DIR / "vectorstore"
    prompts_dir: Path = BASE_DIR / "app" / "prompts"


settings = Settings()
