"""Entry point layanan Gen AI Marching Pose.

Jalankan lokal :  uvicorn app.main:app --reload --port 8000   (dari root repo)
Dokumentasi    :  http://localhost:8000/docs  (Swagger / OpenAPI)
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import settings
from app.deps import ServiceError
from app.routers import chat, intent
from app.schemas import HealthResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("genai")


@asynccontextmanager
async def lifespan(app: FastAPI):
    from app.services.chat_service import ChatService
    from app.services.classifier import IntentClassifier
    from app.services.llm import get_llm
    from app.services.retriever import build_retriever
    from app.services.sales_history import load_sales_history

    app.state.classifier = app.state.retriever = app.state.chat_service = None
    app.state.llm = get_llm()
    try:
        app.state.classifier = IntentClassifier(settings.model_path)
    except FileNotFoundError:
        log.error("Model %s tidak ditemukan. Jalankan: python scripts/train_intent.py", settings.model_path)
    try:
        app.state.retriever = build_retriever(
            settings.kb_path, settings.vectorstore_dir, settings.embedding_model, settings.retriever_backend
        )
        log.info("Retriever aktif: %s", app.state.retriever.name)
    except FileNotFoundError:
        log.error("Knowledge base %s tidak ditemukan. Jalankan: python scripts/build_knowledge_base.py", settings.kb_path)
    if app.state.classifier and app.state.retriever:
        app.state.chat_service = ChatService(
            app.state.classifier, app.state.retriever, app.state.llm,
            history=load_sales_history(settings.sales_history_path),
        )
    yield


app = FastAPI(
    title="Marching Pose Gen AI Service",
    version="1.0.0",
    description="Klasifikasi intent (model buatan tim) + chatbot RAG berbasis Gemini untuk Marching Pose.",
    lifespan=lifespan,
)
app.include_router(intent.router)
app.include_router(chat.router)


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


@app.exception_handler(ServiceError)
async def service_error_handler(_: Request, exc: ServiceError):
    return _error(exc.status, exc.code, exc.message)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {}
    field = ".".join(str(p) for p in first.get("loc", []) if p != "body")
    msg = first.get("msg", "Input tidak valid.").removeprefix("Value error, ")
    return _error(422, "INVALID_INPUT", f"{field}: {msg}" if field else msg)


_HTTP_CODES = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(_: Request, exc: StarletteHTTPException):
    # 404/405/dll. bawaan FastAPI berbentuk {"detail": ...}; samakan dengan format error kontrak
    code = _HTTP_CODES.get(exc.status_code, "HTTP_ERROR")
    message = exc.detail if isinstance(exc.detail, str) else "Permintaan tidak dapat diproses."
    return _error(exc.status_code, code, message)


@app.exception_handler(Exception)
async def unhandled_error_handler(_: Request, exc: Exception):
    log.exception("Unhandled error: %s", exc)
    return _error(500, "INTERNAL_ERROR", "Terjadi kesalahan pada layanan AI.")


@app.get("/", include_in_schema=False)
def root():
    # halaman utama (mis. tab App di Hugging Face Spaces) langsung ke Swagger
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse, tags=["health"])
def health(request: Request):
    s = request.app.state
    ok = s.classifier is not None and s.retriever is not None
    return HealthResponse(
        status="ok" if ok else "degraded",
        model_loaded=s.classifier is not None,
        retriever=getattr(s.retriever, "name", None),
        llm_configured=s.llm.available,
    )
