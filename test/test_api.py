from conftest import HEADERS, FakeLLM

from app.services.llm import LLMQuotaExceeded


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_requires_api_key(client):
    r = client.post("/api/v1/predict-intent", json={"text": "harga snare"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "UNAUTHORIZED"


def test_predict_intent_contract(client):
    r = client.post("/api/v1/predict-intent", json={"text": "harga snare drum berapa kak"}, headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] in {"tanya_produk", "pemesanan", "keluhan", "lainnya"}
    assert 0 <= body["confidence"] <= 1


def test_invalid_input_empty_and_too_long(client):
    for payload in ({"text": "   "}, {"text": "a" * 501}, {}):
        r = client.post("/api/v1/predict-intent", json=payload, headers=HEADERS)
        assert r.status_code == 422
        assert r.json()["error"]["code"] == "INVALID_INPUT"


def test_customer_rag_uses_llm_and_returns_sources(client):
    svc = client.app.state.chat_service
    old, svc.llm = svc.llm, FakeLLM("Ada Kak, snare drum mulai Rp 435.000.")
    try:
        r = client.post("/api/v1/chat/customer", json={"message": "harga snare drum berapa kak", "session_id": "s1"}, headers=HEADERS)
    finally:
        svc.llm = old
    body = r.json()
    assert r.status_code == 200
    assert body["route"] == "rag" and body["fallback"] is False
    assert body["answer"].startswith("Ada Kak") and body["sources"] and body["session_id"] == "s1"


def test_customer_fallback_when_quota_exceeded(client):
    svc = client.app.state.chat_service
    old, svc.llm = svc.llm, FakeLLM(error=LLMQuotaExceeded("quota"))
    try:
        r = client.post("/api/v1/chat/customer", json={"message": "harga snare drum berapa kak"}, headers=HEADERS)
    finally:
        svc.llm = old
    body = r.json()
    assert r.status_code == 200 and body["fallback"] is True
    assert body["whatsapp_url"].startswith("https://wa.me/6281234567890")


def test_complaint_is_handed_off_without_llm(client):
    svc = client.app.state.chat_service
    fake = FakeLLM()
    old, svc.llm = svc.llm, fake
    try:
        r = client.post("/api/v1/chat/customer", json={"message": "barang yang saya terima rusak, saya kecewa, minta ganti"}, headers=HEADERS)
    finally:
        svc.llm = old
    body = r.json()
    assert body["intent"] == "keluhan" and body["handoff"] is True and body["route"] == "handoff"
    assert fake.calls == []


def test_owner_chat_and_llm_error_mapping(client):
    svc = client.app.state.chat_service
    payload = {"question": "omzet bulan ini berapa?", "sales_context": {"periode": "2026-11", "total_omzet": 48250000}}
    old = svc.llm
    try:
        svc.llm = FakeLLM("Omzet November 2026 Rp 48.250.000.")
        r = client.post("/api/v1/chat/owner", json=payload, headers=HEADERS)
        assert r.status_code == 200 and "48.250.000" in r.json()["answer"]
        assert "48250000" in svc.llm.calls[0][0]["text"]

        svc.llm = FakeLLM(error=LLMQuotaExceeded("quota"))
        r = client.post("/api/v1/chat/owner", json=payload, headers=HEADERS)
        assert r.status_code == 429 and r.json()["error"]["code"] == "LLM_QUOTA_EXCEEDED"
    finally:
        svc.llm = old


def test_owner_requires_sales_context(client):
    r = client.post("/api/v1/chat/owner", json={"question": "omzet?", "sales_context": {}}, headers=HEADERS)
    assert r.status_code == 422


def test_out_of_context_is_refused_without_llm(client):
    svc = client.app.state.chat_service
    fake = FakeLLM()
    old, svc.llm = svc.llm, fake
    try:
        r = client.post("/api/v1/chat/customer", json={"message": "siapa presiden indonesia sekarang?"}, headers=HEADERS)
    finally:
        svc.llm = old
    body = r.json()
    assert body["route"] == "refusal" and "hanya dapat membantu" in body["answer"]
    assert fake.calls == []


def test_store_info_with_intent_lainnya_is_answered_via_rag(client):
    # FAQ tim DS memberi label "lainnya" untuk info toko -> tetap dijawab dari knowledge base
    svc = client.app.state.chat_service
    fake = FakeLLM("Jam operasional kami 09.00-17.00 WIB, Kak.")
    old, svc.llm = svc.llm, fake
    try:
        r = client.post("/api/v1/chat/customer", json={"message": "toko buka jam berapa?"}, headers=HEADERS)
    finally:
        svc.llm = old
    body = r.json()
    assert body["intent"] == "lainnya" and body["route"] == "rag"
    assert any(s["title"] == "Jam buka" for s in body["sources"]) and len(fake.calls) == 1


def test_greeting_uses_template(client):
    r = client.post("/api/v1/chat/customer", json={"message": "halo kak"}, headers=HEADERS)
    assert r.json()["route"] == "greeting"


def test_complaint_uses_ds_faq_answer_and_whatsapp(client):
    svc = client.app.state.chat_service
    fake = FakeLLM()
    old, svc.llm = svc.llm, fake
    try:
        r = client.post("/api/v1/chat/customer", json={"message": "barang datang rusak kak"}, headers=HEADERS)
    finally:
        svc.llm = old
    body = r.json()
    assert body["handoff"] is True and "foto/video" in body["answer"]
    assert body["whatsapp_url"].startswith("https://wa.me/62") and fake.calls == []


def test_404_and_405_use_error_format(client):
    # backend Express hanya membaca {"error": {"code", "message"}}, bukan {"detail": ...}
    r = client.get("/api/v1/tidak-ada", headers=HEADERS)
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "NOT_FOUND"
    assert "detail" not in r.json()
    r = client.get("/api/v1/predict-intent", headers=HEADERS)
    assert r.status_code == 405
    assert r.json()["error"]["code"] == "METHOD_NOT_ALLOWED"


def test_missing_field_uses_error_format(client):
    r = client.post("/api/v1/chat/customer", json={}, headers=HEADERS)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "INVALID_INPUT"
    assert "detail" not in r.json()


def test_gemini_client_timeout_below_backend_limit():
    # Express memutus di detik ke-20; Gemini harus selesai (atau timeout) lebih dulu, tanpa retry
    from app.config import settings
    from app.services.llm import GeminiClient

    assert settings.llm_timeout_seconds < 20
    opts = GeminiClient("dummy-key", "m", 15, 0.3)._client._api_client._http_options
    assert opts.timeout == 15000
    assert opts.retry_options.attempts == 1


def test_owner_regions_are_completed_with_zero(client):
    # backend hanya mengirim wilayah yang ada pesanannya; 7 wilayah dilengkapi 0 sebelum ke Gemini
    from app.config import WILAYAH
    svc = client.app.state.chat_service
    old = svc.llm
    try:
        svc.llm = FakeLLM("ok")
        ctx = {"bulan_ini": {"periode": "2026-12", "total_omzet": 950000, "jumlah_pesanan": 2},
               "omzet_per_wilayah_bulan_ini": [
                   {"wilayah": "D.I. Yogyakarta", "total_omzet": 950000, "jumlah_pesanan": 1},
                   {"wilayah": "Tidak diketahui", "total_omzet": 0, "jumlah_pesanan": 1}]}
        r = client.post("/api/v1/chat/owner", json={"question": "ada pesanan dari papua?", "sales_context": ctx}, headers=HEADERS)
        assert r.status_code == 200
        prompt = svc.llm.calls[0][0]["text"]
        for w in WILAYAH + ["Tidak diketahui"]:
            assert f'"wilayah": "{w}"' in prompt, w
        assert prompt.count('"wilayah": "D.I. Yogyakarta"') == 1  # tidak diduplikasi
    finally:
        svc.llm = old


class _FixedRetriever:
    """Retriever palsu dengan skor tetap (meniru hybrid: min_score 0.22)."""
    name, min_score = "fixed", 0.22

    def __init__(self, scored):
        self.scored = scored

    def search(self, query, k=4):
        from app.services.retriever import RetrievedChunk
        return [RetrievedChunk(f"c{i}", f"isi {t}", "faq", t, s) for i, (t, s) in enumerate(self.scored)][:k]


def _customer_with(client, retriever, message):
    svc = client.app.state.chat_service
    fake = FakeLLM("Jawaban palsu.")
    old = svc.llm, svc.retriever
    svc.llm, svc.retriever = fake, retriever
    try:
        body = client.post("/api/v1/chat/customer", json={"message": message}, headers=HEADERS).json()
    finally:
        svc.llm, svc.retriever = old
    return body, fake


def test_lainnya_strict_threshold_is_gate_only(client):
    # Bug FE: "Alamat tokonya di mana dan buka di jam berapa" -> Jam buka 0.455, Alamat toko 0.368.
    # Ambang ketat (0.22 x 1.8) hanya untuk dokumen teratas; "Alamat toko" tetap ikut ke konteks.
    ret = _FixedRetriever([("Jam buka", 0.455), ("Alamat toko", 0.368), ("Lokasi kantor", 0.15)])
    body, fake = _customer_with(client, ret, "Alamat tokonya di mana dan buka di jam berapa")
    assert body["intent"] == "lainnya" and body["route"] == "rag"
    assert [s["title"] for s in body["sources"]] == ["Jam buka", "Alamat toko"]
    assert "Alamat toko" in fake.calls[0][-1]["text"]


def test_lainnya_still_refused_when_top_doc_below_gate(client):
    ret = _FixedRetriever([("Jam buka", 0.33), ("Alamat toko", 0.30)])
    body, fake = _customer_with(client, ret, "siapa presiden indonesia sekarang?")
    assert body["route"] == "refusal" and fake.calls == []


def test_question_parts_split():
    from app.services.chat_service import _question_parts
    assert _question_parts("📍 Alamat & jam operasional toko?") == ["Alamat", "jam operasional toko"]
    assert _question_parts("harga bass drum 16 inch dan alamat tokonya") == ["harga bass drum 16 inch", "alamat tokonya"]
    assert _question_parts("toko buka jam berapa?") == ["toko buka jam berapa"]


class _PartRetriever(_FixedRetriever):
    """Pertanyaan utuh hanya menemukan dokumen jam; bagian "Alamat" menemukan alamat."""

    def search(self, query, k=4):
        from app.services.retriever import RetrievedChunk
        if query.strip().lower() == "alamat":
            return [RetrievedChunk("a", "isi alamat", "faq", "Alamat toko", 0.395)][:k]
        jam = [("Profil jam", 0.54), ("Jam buka", 0.48), ("Hari buka", 0.39), ("Jam malam", 0.38)]
        return [RetrievedChunk(f"j{i}", "isi", "faq", t, s) for i, (t, s) in enumerate(jam)][:k]


def test_multi_part_question_keeps_each_topic(client):
    # Bug FE: tombol "📍 Alamat & jam operasional toko?" -> 4 dokumen teratas semuanya soal jam
    body, fake = _customer_with(client, _PartRetriever([]), "📍 Alamat & jam operasional toko?")
    assert body["route"] == "rag" and "Alamat toko" in [s["title"] for s in body["sources"]]
    assert len(body["sources"]) <= 6
