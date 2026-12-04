"""Hybrid retriever combining BM25 (sparse) + Dense (FAISS) via Reciprocal Rank Fusion."""

from typing import Optional

from biomed_rag.retrieval import BM25Index, DenseIndex


class HybridRetriever:
    """Combines BM25Index and DenseIndex from biomed_rag.retrieval using RRF."""

    def __init__(
        self,
        bm25: Optional[BM25Index] = None,
        dense: Optional[DenseIndex] = None,
        rrf_k: int = 60,
        bm25_weight: float = 0.5,
        dense_weight: float = 0.5,
    ):
        if bm25 is None and dense is None:
            raise ValueError("HybridRetriever requires at least one of bm25 or dense index.")
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

    @classmethod
    def from_chunks(
        cls,
        chunks: list[dict],
        encoder_name: str = "pritamdeka/S-PubMedBert-MS-MARCO",
        fallback_encoder: Optional[str] = "sentence-transformers/all-MiniLM-L6-v2",
        use_dense: bool = True,
        rrf_k: int = 60,
        bm25_weight: float = 0.5,
        dense_weight: float = 0.5,
        logger=None,
    ) -> "HybridRetriever":
        """Build in-memory BM25 (and optionally Dense) indexes over the same chunks."""
        bm25 = BM25Index().build(chunks, logger=logger)
        dense = None
        if use_dense:
            model, used = DenseIndex.load_encoder(encoder_name, fallback=fallback_encoder, logger=logger)
            dense = DenseIndex(used, model=model).build(chunks, logger=logger)
        return cls(
            bm25=bm25,
            dense=dense,
            rrf_k=rrf_k,
            bm25_weight=bm25_weight,
            dense_weight=dense_weight,
        )

    def _fuse_single(self, query: str, k: int) -> list[dict]:
        candidate_k = max(k * 3, k)
        fused: dict[str, dict] = {}
        scores: dict[str, float] = {}

        if self.bm25 is not None:
            bm25_hits = self.bm25.search([query], k=candidate_k)[0]
            for rank, chunk in enumerate(bm25_hits, start=1):
                cid = chunk["chunk_id"]
                fused.setdefault(cid, dict(chunk))
                fused[cid]["bm25_rank"] = rank
                scores[cid] = scores.get(cid, 0.0) + self.bm25_weight / (self.rrf_k + rank)

        if self.dense is not None:
            dense_hits = self.dense.search([query], k=candidate_k)[0]
            for rank, chunk in enumerate(dense_hits, start=1):
                cid = chunk["chunk_id"]
                fused.setdefault(cid, dict(chunk))
                fused[cid]["dense_rank"] = rank
                scores[cid] = scores.get(cid, 0.0) + self.dense_weight / (self.rrf_k + rank)

        ranked_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:k]
        results = []
        for cid in ranked_ids:
            item = dict(fused[cid])
            item["score"] = float(scores[cid])
            results.append(item)
        return results

    def search(self, queries, k: int = 5) -> list[list[dict]]:
        """Search interface matching biomed_rag.retrieval (accepts str or list[str])."""
        qs = [queries] if isinstance(queries, str) else list(queries)
        return [self._fuse_single(q, k) for q in qs]
