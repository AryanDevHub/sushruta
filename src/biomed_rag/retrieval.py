"""
Block 2 — dense (FAISS) and sparse (BM25) retrieval over the SAME chunks.

SEAM 5: the encoder is a runtime argument, never a literal. An embedding
ablation is then a second invocation of build_index with --encoder.
"""
import json
import pickle
import re

import numpy as np

from .config import INDEX

_TOKEN = re.compile(r"[a-z0-9]+")


def bm25_tokenize(text):
    return _TOKEN.findall(text.lower())


FASTEMBED_DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class _FastEmbedAdapter:
    """Minimal SentenceTransformer-compatible wrapper around fastembed.TextEmbedding."""

    def __init__(self, model_name: str = FASTEMBED_DEFAULT_MODEL):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._embedder = TextEmbedding(model_name=model_name)

    def encode(
        self,
        texts,
        batch_size: int = 64,
        convert_to_numpy: bool = True,  # noqa: ARG002
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,  # noqa: ARG002
    ):
        if isinstance(texts, str):
            texts = [texts]
        vecs = np.asarray(
            list(self._embedder.embed(texts, batch_size=batch_size)),
            dtype="float32",
        )
        if normalize_embeddings and len(vecs) > 0:
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = vecs / np.maximum(norms, 1e-12)
        return vecs


class DenseIndex:
    """L2-normalised embeddings + FAISS inner product (== cosine)."""

    def __init__(self, encoder_name, model=None, index=None, chunks=None):
        self.encoder_name = encoder_name
        self.model = model
        self.index = index
        self.chunks = chunks or []

    @staticmethod
    def load_encoder(encoder_name, fallback=None, logger=None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            if logger:
                logger.info(
                    f"sentence-transformers not installed; using fastembed ({FASTEMBED_DEFAULT_MODEL})"
                )
            return _FastEmbedAdapter(FASTEMBED_DEFAULT_MODEL), FASTEMBED_DEFAULT_MODEL

        try:
            return SentenceTransformer(encoder_name), encoder_name
        except Exception as e:  # noqa: BLE001 - fallback is the point
            if not fallback:
                raise
            if logger:
                logger.warning(f"encoder {encoder_name} failed ({e}); falling back to {fallback}")
            return SentenceTransformer(fallback), fallback

    def encode(self, texts, batch_size=64, show=False):
        v = self.model.encode(
            texts, batch_size=batch_size, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=show,
        )
        return v.astype("float32")

    def build(self, chunks, batch_size=64, logger=None):
        import faiss

        self.chunks = chunks
        vecs = self.encode([c["text"] for c in chunks], batch_size=batch_size, show=True)
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        if logger:
            logger.info(f"dense index: {self.index.ntotal} vectors, dim={vecs.shape[1]}")
        return self

    def search(self, queries, k=5):
        q = self.encode(queries if isinstance(queries, list) else [queries])
        scores, idx = self.index.search(q, k)
        return [
            [dict(self.chunks[i], score=float(s)) for i, s in zip(row_i, row_s) if i >= 0]
            for row_i, row_s in zip(idx, scores)
        ]

    def save(self, name="dense"):
        import faiss

        INDEX.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(INDEX / f"{name}.faiss"))
        with open(INDEX / f"{name}.meta.json", "w") as f:
            json.dump({"encoder": self.encoder_name, "n": len(self.chunks)}, f)

    @classmethod
    def restore(cls, chunks, name="dense", logger=None):
        import faiss

        with open(INDEX / f"{name}.meta.json") as f:
            meta = json.load(f)
        model, used = cls.load_encoder(meta["encoder"], logger=logger)
        obj = cls(used, model=model, index=faiss.read_index(str(INDEX / f"{name}.faiss")),
                  chunks=chunks)
        return obj


class BM25Index:
    """rank_bm25 over the same chunk list — the attributable-gain baseline."""

    def __init__(self, chunks=None, bm25=None):
        self.chunks = chunks or []
        self.bm25 = bm25

    def build(self, chunks, logger=None):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.bm25 = BM25Okapi([bm25_tokenize(c["text"]) for c in chunks])
        if logger:
            logger.info(f"bm25 index: {len(chunks)} chunks")
        return self

    def search(self, queries, k=5):
        single = not isinstance(queries, list)
        qs = [queries] if single else queries
        out = []
        for q in qs:
            scores = self.bm25.get_scores(bm25_tokenize(q))
            top = np.argsort(scores)[::-1][:k]
            out.append([dict(self.chunks[i], score=float(scores[i])) for i in top])
        return out

    def save(self, name="bm25"):
        INDEX.mkdir(parents=True, exist_ok=True)
        with open(INDEX / f"{name}.pkl", "wb") as f:
            pickle.dump(self.bm25, f)

    @classmethod
    def restore(cls, chunks, name="bm25"):
        with open(INDEX / f"{name}.pkl", "rb") as f:
            return cls(chunks=chunks, bm25=pickle.load(f))


def get_retriever(arm, chunks, cfg, logger=None):
    """arm: 'dense' | 'bm25' | 'none'."""
    if arm == "dense":
        return DenseIndex.restore(chunks, logger=logger)
    if arm == "bm25":
        return BM25Index.restore(chunks)
    if arm == "none":
        return None
    raise ValueError(f"unknown arm: {arm}")
