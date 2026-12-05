import os
import sys
from pathlib import Path

# Konfigurasi deterministik untuk test: tanpa Gemini sungguhan, retriever TF-IDF (cepat).
os.environ["GEMINI_API_KEY"] = ""
os.environ["SERVICE_API_KEY"] = "test-key"
os.environ["RETRIEVER_BACKEND"] = "tfidf"
os.environ["OWNER_WA_NUMBER"] = "081234567890"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

HEADERS = {"X-API-Key": "test-key"}


class FakeLLM:
    available = True

    def __init__(self, reply="Jawaban dari Gemini (palsu).", error=None):
        self.reply, self.error, self.calls = reply, error, []

    def generate(self, system_prompt, messages, max_tokens=512):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return self.reply


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c
