"""Retriever untuk RAG.

Backend utama : hybrid = ChromaDB (vector database) + model embedding sentence-transformers
                multilingual, digabung dengan skor TF-IDF (lihat HybridRetriever).
Backend cadangan: TF-IDF cosine similarity (scikit-learn), dipakai otomatis bila
                chromadb / sentence-transformers tidak terpasang atau gagal dimuat,
                sehingga layanan tetap jalan (mis. di laptop atau free tier dengan RAM kecil).

Sumber dokumen: data/processed/kb_chunks.jsonl (dibuat oleh scripts/build_knowledge_base.py).
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    title: str


@dataclass
class RetrievedChunk:
    id: str
    text: str
    source: str
    title: str
    score: float


def load_chunks(path: Path) -> list[Chunk]:
    chunks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                chunks.append(Chunk(d["id"], d["text"], d["source"], d.get("title", "")))
    return chunks


class TfidfRetriever:
    name = "tfidf"
    min_score = 0.15  # di bawah ini dianggap tidak relevan

    def __init__(self, chunks: list[Chunk]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        from app.services.preprocess import normalize_text

        self._norm = normalize_text
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([normalize_text(c.title + " " + c.text) for c in chunks])

    def search(self, query: str, k: int = 4) -> list[RetrievedChunk]:
        from sklearn.metrics.pairwise import cosine_similarity

        sims = cosine_similarity(self.vectorizer.transform([self._norm(query)]), self.matrix)[0]
        top = sims.argsort()[::-1][:k]
        return [RetrievedChunk(**self.chunks[i].__dict__, score=round(float(sims[i]), 4)) for i in top]


class ChromaRetriever:
    name = "chroma"
    min_score = 0.30

    def __init__(self, chunks: list[Chunk], persist_dir: Path, embedding_model: str):
        import chromadb
        from chromadb.utils import embedding_functions

        ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embedding_model)
        client = chromadb.PersistentClient(path=str(persist_dir))
        # nama koleksi memuat hash isi KB -> index otomatis dibangun ulang bila KB berubah
        digest = hashlib.md5("".join(c.id + c.text for c in chunks).encode()).hexdigest()[:8]
        name = f"marching_pose_kb_{digest}"
        self.collection = client.get_or_create_collection(
            name=name, embedding_function=ef, metadata={"hnsw:space": "cosine"}
        )
        if self.collection.count() != len(chunks):
            log.info("Membangun index Chroma (%d chunk)...", len(chunks))
            self.collection.upsert(
                ids=[c.id for c in chunks],
                documents=[c.text for c in chunks],
                metadatas=[{"source": c.source, "title": c.title} for c in chunks],
            )

    def search(self, query: str, k: int = 4) -> list[RetrievedChunk]:
        from app.services.preprocess import normalize_text

        # query dinormalisasi dulu ("gimana" -> "bagaimana") agar embedding lebih akurat
        res = self.collection.query(query_texts=[normalize_text(query) or query], n_results=k)
        out = []
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            out.append(
                RetrievedChunk(cid, doc, meta.get("source", ""), meta.get("title", ""), round(1 - float(dist), 4))
            )
        return out


class HybridRetriever:
    """Gabungan skor embedding (Chroma) dan TF-IDF.

    Embedding menangkap makna/sinonim ("kirim ke papua" -> pengiriman luar pulau), TF-IDF menangkap
    nama produk, ukuran, dan typo. Hasil evaluasi (16 pertanyaan, notebooks/03) ada di README.
    Bobot alpha=0.3 TIDAK di-tuning ulang pada set evaluasi yang sama agar tidak overfitting.
    """

    name = "hybrid"
    min_score = 0.22

    def __init__(self, dense: ChromaRetriever, sparse: TfidfRetriever, alpha: float = 0.3):
        self.dense, self.sparse, self.alpha = dense, sparse, alpha

    def search(self, query: str, k: int = 4) -> list[RetrievedChunk]:
        pool: dict[str, RetrievedChunk] = {}
        scores: dict[str, float] = {}
        for weight, results in ((self.alpha, self.dense.search(query, 10)), (1 - self.alpha, self.sparse.search(query, 10))):
            for c in results:
                pool[c.id] = c
                scores[c.id] = scores.get(c.id, 0.0) + weight * max(c.score, 0.0)
        top = sorted(scores, key=scores.get, reverse=True)[:k]
        return [RetrievedChunk(pool[i].id, pool[i].text, pool[i].source, pool[i].title, round(scores[i], 4)) for i in top]


def build_retriever(kb_path: Path, persist_dir: Path, embedding_model: str, backend: str = "auto"):
    chunks = load_chunks(kb_path)
    sparse = TfidfRetriever(chunks)
    if backend == "tfidf":
        return sparse
    try:
        dense = ChromaRetriever(chunks, persist_dir, embedding_model)
    except Exception as exc:  # noqa: BLE001
        if backend in ("chroma", "hybrid"):
            raise
        log.warning("Chroma/embedding tidak tersedia (%s); memakai retriever TF-IDF.", exc)
        return sparse
    return dense if backend == "chroma" else HybridRetriever(dense, sparse)
