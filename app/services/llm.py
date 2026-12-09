"""Klien Gemini API (fitur generatif tambahan).

Semua kegagalan diterjemahkan ke exception milik layanan ini agar orkestrator
bisa memberi fallback yang jelas (kuota habis, timeout, layanan tidak tersedia).
"""
from __future__ import annotations

import logging

from app.config import settings

log = logging.getLogger(__name__)


class LLMError(Exception):
    code = "LLM_UNAVAILABLE"
    http_status = 503


class LLMQuotaExceeded(LLMError):
    code = "LLM_QUOTA_EXCEEDED"
    http_status = 429


class LLMTimeout(LLMError):
    code = "LLM_TIMEOUT"
    http_status = 504


class GeminiClient:
    def __init__(self, api_key: str, model: str, timeout_s: float, temperature: float):
        self.model = model
        self.temperature = temperature
        self._client = None
        if not api_key:
            log.warning("GEMINI_API_KEY kosong: chatbot akan selalu memakai jawaban fallback.")
            return
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(
            api_key=api_key,
            # 1 percobaan saja (tanpa retry) agar total waktu tetap <= timeout_s,
            # di bawah batas 20 detik backend Express
            http_options=types.HttpOptions(
                timeout=int(timeout_s * 1000), retry_options=types.HttpRetryOptions(attempts=1)
            ),
        )

    @property
    def available(self) -> bool:
        return self._client is not None

    def generate(self, system_prompt: str, messages: list[dict], max_tokens: int = 512) -> str:
        """messages: [{"role": "user"|"model", "text": "..."}]"""
        if not self._client:
            raise LLMError("Gemini API key belum dikonfigurasi.")
        types = self._types
        contents = [
            types.Content(role=m["role"], parts=[types.Part(text=m["text"])]) for m in messages
        ]
        try:
            resp = self._client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=self.temperature,
                    max_output_tokens=max_tokens,
                ),
            )
        except Exception as exc:  # noqa: BLE001
            raise _translate(exc) from exc
        text = (resp.text or "").strip()
        if not text:
            raise LLMError("Gemini mengembalikan jawaban kosong.")
        return text


def _translate(exc: Exception) -> LLMError:
    import httpx
    from google.genai import errors

    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return LLMTimeout("Gemini tidak merespons dalam batas waktu.")
    if isinstance(exc, errors.APIError):
        if getattr(exc, "code", None) == 429:
            return LLMQuotaExceeded("Kuota Gemini API habis atau terkena rate limit.")
        return LLMError(f"Gemini API error {getattr(exc, 'code', '')}: {getattr(exc, 'message', exc)}")
    return LLMError(f"Gagal memanggil Gemini: {exc}")


def get_llm() -> GeminiClient:
    return GeminiClient(
        settings.gemini_api_key, settings.gemini_model, settings.llm_timeout_seconds, settings.llm_temperature
    )
