#!/usr/bin/env python
"""One question end to end on the real model. Reports VRAM and latency."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from biomed_rag import data
from biomed_rag.config import INDEX, load_config
from biomed_rag.generate import get_generator
from biomed_rag.pipeline import answer_question
from biomed_rag.retrieval import get_retriever
from biomed_rag.runlog import setup_logger

log = setup_logger("smoke")
cfg = load_config()
t = time.time()
gen = get_generator(cfg, logger=log)
log.info(f"model load {time.time() - t:.1f}s  "
         f"vram_alloc_GB={torch.cuda.memory_allocated() / 1e9:.2f} "
         f"reserved={torch.cuda.memory_reserved() / 1e9:.2f}")

chunks = data.read_jsonl(INDEX / "chunks.jsonl")
ret = get_retriever("dense", chunks, cfg, log)
log.info(f"after encoder vram_alloc_GB={torch.cuda.memory_allocated() / 1e9:.2f}")

q = [x for x in data.read_jsonl(data.QUESTIONS_PATH) if x["split"] == "scored"][0]
t = time.time()
rec = answer_question(q["question"], "dense", ret, gen, cfg)
log.info(f"generation {time.time() - t:.1f}s")
log.info("Q: " + q["question"])
log.info(json.dumps({k: rec[k] for k in ("abstained", "decision", "answer_text", "parse_ok")},
                    indent=1))
log.info("citations: " + json.dumps(rec["citations"], indent=1)[:1200])
log.info(f"gold_doc={q['gold_doc_id']} gold_decision={q['final_decision']} "
         f"retrieved={[c['doc_id'] for c in rec['retrieved']]}")
log.info(f"peak_vram_GB={torch.cuda.max_memory_allocated() / 1e9:.2f}")
