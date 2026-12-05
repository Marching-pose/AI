"""Dependency FastAPI: autentikasi antar-layanan dan akses komponen yang dimuat saat startup."""
from __future__ import annotations

import secrets

from fastapi import Header, Request

from app.config import settings


class ServiceError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    # Jika SERVICE_API_KEY tidak di-set (pengembangan lokal), autentikasi dilewati.
    if settings.service_api_key and not (
        x_api_key and secrets.compare_digest(x_api_key, settings.service_api_key)
    ):
        raise ServiceError(401, "UNAUTHORIZED", "Header X-API-Key tidak valid.")


def get_classifier(request: Request):
    clf = request.app.state.classifier
    if clf is None:
        raise ServiceError(503, "MODEL_NOT_LOADED", "Model intent belum tersedia. Jalankan scripts/train_intent.py.")
    return clf


def get_chat_service(request: Request):
    svc = request.app.state.chat_service
    if svc is None:
        raise ServiceError(503, "MODEL_NOT_LOADED", "Layanan chatbot belum siap (model atau knowledge base belum ada).")
    return svc
