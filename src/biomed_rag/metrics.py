"""
Block 5/6 — metrics, reported separately.

recall@k and MRR are retrieval only. citation_ok and abstain_rate are answer
quality. A single accuracy figure hides which of the four failure modes fired
(App_lunit/project/clineval/README.md:11-17), so they never get averaged here.
"""


def gold_hit_rank(retrieved, gold_doc_id):
    """1-based rank of the first chunk belonging to the gold document, else None.

    gold_match=any_chunk (config.yaml): a gold context can span several chunks,
    so any chunk of the gold document counts as the hit.
    """
    for i, c in enumerate(retrieved, start=1):
        if c["doc_id"] == gold_doc_id:
            return i
    return None


def retrieval_metrics(rows, k):
    """rows: [{gold_doc_id, retrieved}] for one arm."""
    n = len(rows)
    if n == 0:
        return {"n": 0, "recall_at_k": None, "mrr": None, "k": k}
    hits, rr = 0, 0.0
    for r in rows:
        rank = gold_hit_rank(r["retrieved"][:k], r["gold_doc_id"])
        if rank:
            hits += 1
            rr += 1.0 / rank
    return {"n": n, "k": k, "recall_at_k": hits / n, "mrr": rr / n}


def decision_accuracy(rows):
    """rows: [{decision, final_decision}]. Abstentions count as not correct and
    are reported alongside, never folded into the same number."""
    scored = [r for r in rows if r.get("final_decision")]
    if not scored:
        return {"n": 0, "accuracy": None, "abstained": 0}
    correct = sum(1 for r in scored if r.get("decision") == r["final_decision"])
    return {
        "n": len(scored),
        "accuracy": correct / len(scored),
        "abstained": sum(1 for r in scored if r.get("abstained")),
    }


def abstention_rate(rows):
    """rows: answers on the unanswerable slice. Correct behaviour is abstaining."""
    n = len(rows)
    if n == 0:
        return {"n": 0, "abstain_rate": None}
    return {"n": n, "abstain_rate": sum(1 for r in rows if r.get("abstained")) / n}


def citation_resolution_rate(rows):
    """Share of citations whose quote is a verbatim span of the cited chunk.

    Machine-checkable precondition for citation quality, NOT the quality itself:
    a resolved span can still fail to support its sentence. The human labels in
    artifacts/citation_labels.jsonl are what measure support.
    """
    cits = [c for r in rows for c in r.get("citations", [])]
    if not cits:
        return {"n": 0, "resolved_rate": None}
    return {"n": len(cits), "resolved_rate": sum(1 for c in cits if c.get("resolved")) / len(cits)}
