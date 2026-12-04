#!/usr/bin/env python
"""Block 2 — chunk the corpus, build the dense (FAISS) and BM25 indexes.

SEAM 5: --encoder overrides config.yaml, so an embedding ablation is a second
invocation of this script rather than an edit.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biomed_rag import data
from biomed_rag.chunking import chunk_corpus
from biomed_rag.config import INDEX, load_config, seed_everything, ensure_dirs
from biomed_rag.retrieval import BM25Index, DenseIndex
from biomed_rag.runlog import make_run_tag, save_metrics, setup_logger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--encoder", default=None, help="overrides retrieval.encoder (SEAM 5)")
    ap.add_argument("--kw", default="index")
    ap.add_argument("--skip-dense", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    ensure_dirs()
    run_tag = make_run_tag("index", args.kw)
    log = setup_logger(run_tag)

    corpus = data.read_jsonl(data.CORPUS_PATH)
    ch = cfg["chunking"]
    chunks = chunk_corpus(corpus, ch["max_tokens"], ch["overlap_tokens"])
    data.write_jsonl(INDEX / "chunks.jsonl", chunks)
    log.info(f"{len(chunks)} chunks from {len(corpus)} docs")

    BM25Index().build(chunks, log).save()

    used_encoder = None
    if not args.skip_dense:
        name = args.encoder or cfg["retrieval"]["encoder"]
        model, used_encoder = DenseIndex.load_encoder(
            name, cfg["retrieval"]["encoder_fallback"], log
        )
        DenseIndex(used_encoder, model=model).build(
            chunks, cfg["retrieval"]["batch_size"], log
        ).save()

    save_metrics(run_tag, {
        "run_tag": run_tag, "stage": "index", "n_docs": len(corpus), "n_chunks": len(chunks),
        "encoder_requested": args.encoder or cfg["retrieval"]["encoder"],
        "encoder_used": used_encoder,
        "chunking": ch, "config": cfg,
    })


if __name__ == "__main__":
    main()
