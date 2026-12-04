#!/usr/bin/env python
"""
Block 6 / SEAM 3b — manual citation labelling.

Writes one JSONL row per (question, sentence, cited span, verdict). Those rows
are the human gold set a later LLM-judge agreement is measured against, so the
span text and offsets are stored with the verdict; a README tally like "27/30"
would mean relabelling from scratch.

Verdicts: s = supported, n = not supported, p = partially supported, ? = unclear.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biomed_rag import data
from biomed_rag.config import ARTIFACTS, ensure_dirs

LABELS = {"s": "supported", "n": "not_supported", "p": "partial", "?": "unclear"}
OUT = ARTIFACTS / "citation_labels.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="artifacts/answers_{run_tag}.jsonl")
    ap.add_argument("--arm", default="dense")
    ap.add_argument("--n", type=int, default=30, help="questions to label")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--labeller", required=True,
                    help="who is labelling; stored on every row so the provenance of the "
                         "human gold set is never in question")
    args = ap.parse_args()

    ensure_dirs()
    rows = [r for r in data.read_jsonl(args.answers)
            if r["arm"] == args.arm and r["split"] == "scored" and not r["abstained"]]
    done = set()
    if Path(args.out).exists():
        for r in data.read_jsonl(args.out):
            done.add((r["qid"], r["sentence"]))

    labelled = 0
    with open(args.out, "a") as f:
        for rec in rows[:args.n]:
            print("\n" + "=" * 78)
            print(f"qid={rec['qid']}  Q: {rec['question']}")
            spans = {c["chunk_id"]: c for c in rec["retrieved"]}
            for cit in rec["citations"]:
                if (rec["qid"], cit["sentence"]) in done:
                    continue
                chunk = spans.get(cit["chunk_id"])
                span_text = ""
                if chunk and cit["char_start"] is not None:
                    off = cit["char_start"] - chunk["char_start"]
                    span_text = chunk["text"][off:off + (cit["char_end"] - cit["char_start"])]
                print("-" * 78)
                print(f"SENTENCE : {cit['sentence']}")
                print(f"CITED    : {cit['chunk_id']} chars {cit['char_start']}-{cit['char_end']} "
                      f"(resolved={cit['resolved']})")
                print(f"SPAN     : {span_text.strip() or cit.get('quote', '')}")
                v = ""
                while v not in LABELS:
                    v = input("verdict [s]upported / [n]ot / [p]artial / [?]: ").strip().lower()
                f.write(json.dumps({
                    "qid": rec["qid"], "arm": rec["arm"], "question": rec["question"],
                    "sentence": cit["sentence"], "chunk_id": cit["chunk_id"],
                    "char_start": cit["char_start"], "char_end": cit["char_end"],
                    "quote": cit.get("quote", ""), "span_text": span_text,
                    "resolved": cit["resolved"], "verdict": LABELS[v],
                    "labeller": args.labeller,
                }) + "\n")
                f.flush()
                labelled += 1
    print(f"\nwrote {labelled} labels to {args.out}")


if __name__ == "__main__":
    main()
