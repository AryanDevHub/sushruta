#!/usr/bin/env python
"""Phase 1 — fetch 30-50 public oncology documents (PMC OA + NCI PDQ) and chunk with metadata."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biomed_rag import data
from biomed_rag.config import DATA, ensure_dirs, load_config
from biomed_rag.runlog import make_run_tag, save_metrics, setup_logger
from ingestion import chunk_oncology_corpus, fetch_oncology_corpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-docs", type=int, default=None)
    ap.add_argument("--sources", default=None, help="comma-separated: pmc_oa,nci_pdq")
    ap.add_argument("--fetch-pdq-html", action="store_true")
    ap.add_argument("--kw", default="oncology-ingest")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ensure_dirs()
    onco_cfg = cfg.get("oncology", {})
    max_docs = args.max_docs or onco_cfg.get("max_docs", 40)
    sources = (
        [s.strip() for s in args.sources.split(",") if s.strip()]
        if args.sources
        else onco_cfg.get("sources", ["pmc_oa", "nci_pdq"])
    )

    run_tag = make_run_tag("ingest", args.kw)
    log = setup_logger(run_tag)
    log.info(f"fetching up to {max_docs} oncology documents from {sources}")

    docs = fetch_oncology_corpus(
        max_docs=max_docs,
        sources=sources,
        pmc_query=onco_cfg.get("pmc_query", ""),
        nci_pdq_rss=onco_cfg.get("nci_pdq_rss", ""),
        fetch_pdq_html=args.fetch_pdq_html,
    )
    chunks = chunk_oncology_corpus(
        docs,
        max_tokens=onco_cfg.get("max_tokens", cfg["chunking"]["max_tokens"]),
        overlap=onco_cfg.get("overlap_tokens", cfg["chunking"]["overlap_tokens"]),
    )

    corpus_path = DATA / "oncology_corpus.jsonl"
    chunks_path = DATA / "oncology_chunks.jsonl"
    data.write_jsonl(corpus_path, [d.to_biomed_doc() for d in docs])
    data.write_jsonl(chunks_path, chunks)

    log.info(f"wrote {len(docs)} docs -> {corpus_path}")
    log.info(f"wrote {len(chunks)} chunks -> {chunks_path}")
    save_metrics(
        run_tag,
        {
            "run_tag": run_tag,
            "stage": "oncology_ingest",
            "n_docs": len(docs),
            "n_chunks": len(chunks),
            "sources": sources,
            "corpus_path": str(corpus_path),
            "chunks_path": str(chunks_path),
        },
    )


if __name__ == "__main__":
    main()
