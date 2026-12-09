---
title: Marching Pose Gen AI
emoji: 🥁
colorFrom: red
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# Marching Pose — Gen AI Service

REST API (FastAPI) untuk klasifikasi intent dan chatbot RAG Marching Pose (Capstone Asah 2026, tim A26-CS056).

- Dokumentasi interaktif: `/docs`
- Cek status: `/health`
- Endpoint utama (wajib header `X-API-Key`): `POST /api/v1/predict-intent`, `POST /api/v1/chat/customer`, `POST /api/v1/chat/owner`

File ini adalah README untuk repo Hugging Face Space. Kode sumber dan dokumentasi lengkap ada di repo GitHub organisasi: https://github.com/Marching-pose/AI (Space ini disinkron otomatis dari branch `main`).
