#!/usr/bin/env python
"""Phase 2 — run a question through the LangGraph self-correcting oncology RAG agent."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent import HybridRetriever, SelfCorrectingRAG
from biomed_rag import data
from biomed_rag.config import DATA, load_config
from biomed_rag.generate import get_generator
from biomed_rag.retrieval import BM25Index, DenseIndex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", help="Oncology question to answer")
    ap.add_argument("--config", default=None)
    ap.add_argument("--chunks", default=str(DATA / "oncology_chunks.jsonl"))
    ap.add_argument("--backend", default=None, help="echo | openai_api | transformers_4bit")
    ap.add_argument("--bm25-only", action="store_true", help="skip loading dense encoder")
    args = ap.parse_args()

    cfg = load_config(args.config)
    agent_cfg = cfg.get("agent", {})
    chunks = data.read_jsonl(Path(args.chunks))

    bm25 = BM25Index().build(chunks)
    dense = None
    if not args.bm25_only:
        enc = cfg["retrieval"]["encoder"]
        fallback = cfg["retrieval"].get("encoder_fallback")
        model, used = DenseIndex.load_encoder(enc, fallback=fallback)
        dense = DenseIndex(used, model=model).build(chunks)

    retriever = HybridRetriever(
        bm25=bm25,
        dense=dense,
        rrf_k=agent_cfg.get("rrf_k", 60),
        bm25_weight=agent_cfg.get("bm25_weight", 0.5),
        dense_weight=agent_cfg.get("dense_weight", 0.5),
    )
    generator = get_generator(cfg, backend=args.backend)
    rag = SelfCorrectingRAG(
        retriever=retriever,
        generator_llm=generator,
        k=agent_cfg.get("k", cfg["retrieval"]["k"]),
        max_retries=agent_cfg.get("max_retries", 2),
    )
    result = rag.run(args.question)
    print(json.dumps(result.model_dump(), indent=2))


if __name__ == "__main__":
    main()
