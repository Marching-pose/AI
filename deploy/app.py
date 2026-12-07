"""Titik masuk untuk Hugging Face Spaces (SDK Gradio, hardware ZeroGPU gratis).

SDK Docker dan hardware CPU basic di Spaces kini berbayar, jadi Space memakai
SDK Gradio + ZeroGPU yang menjalankan `python app.py`. File ini hanya menyalakan
FastAPI yang sama (app.main:app) di port 7860 — endpoint, X-API-Key, dan format
respons tidak berubah. Seluruh layanan berjalan di CPU (model scikit-learn,
embedding MiniLM, panggilan Gemini via API).

ZeroGPU mematikan Space yang tidak punya fungsi @spaces.GPU saat startup,
sehingga ada satu fungsi kosong `_zerogpu_placeholder` yang tidak pernah dipanggil,
dan laporan startup ZeroGPU dikirim manual sebelum uvicorn jalan.
File ini diunggah ke root Space sebagai app.py.
"""
import os

import spaces  # wajib di-import sebelum torch/library lain di ZeroGPU
import uvicorn


@spaces.GPU
def _zerogpu_placeholder():
    """Tidak dipakai; hanya agar pemeriksaan startup ZeroGPU lolos."""
    return None


if __name__ == "__main__":
    # Gradio biasanya memanggil ini otomatis saat server-nya dinyalakan; karena kita
    # memakai uvicorn langsung, laporan startup ZeroGPU dikirim manual di sini.
    from spaces.zero import zerogpu_mode_enabled, zerogpu_startup

    if zerogpu_mode_enabled():
        zerogpu_startup()

    port = int(os.getenv("PORT", "7860"))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port)
