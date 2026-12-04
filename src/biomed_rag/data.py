"""
Block 1 — corpus and splits.

SEAM 1: the index is built only from split-allowed documents. The gold contexts
of the held-out unanswerable questions never enter the corpus, so abstention is
measured on documents that are genuinely absent rather than filtered afterwards.
"""
import json
import random

from .config import DATA, ensure_dirs

SECTION_JOIN = "\n\n"


def _flatten_context(ctx):
    """PubMedQA `context` is a dict of parallel lists (labels, meshes, contexts).

    Returns (flat_text, sections) where sections are
    {label, text, char_start, char_end} offsets into flat_text, so a citation
    span can be resolved back to a character range of the source document.
    """
    if isinstance(ctx, dict):
        texts = ctx.get("contexts") or []
        labels = ctx.get("labels") or []
    elif isinstance(ctx, (list, tuple)):
        texts, labels = list(ctx), []
    else:
        texts, labels = [str(ctx)], []
    labels = list(labels) + [""] * (len(texts) - len(labels))

    sections, parts, cursor = [], [], 0
    for label, text in zip(labels, texts):
        text = (text or "").strip()
        if not text:
            continue
        start = cursor
        parts.append(text)
        cursor += len(text) + len(SECTION_JOIN)
        sections.append(
            {"label": label or "", "text": text, "char_start": start,
             "char_end": start + len(text)}
        )
    return SECTION_JOIN.join(parts), sections


def load_pubmedqa(cfg, logger=None):
    """Load both configs. Returns (labeled_rows, unlabeled_rows)."""
    from datasets import load_dataset

    d = cfg["data"]
    lab = load_dataset(d["dataset"], d["labeled_config"], split="train")
    unlab = load_dataset(d["dataset"], d["unlabeled_config"], split="train")
    if logger:
        logger.info(f"labeled={len(lab)} rows, fields={lab.column_names}")
        logger.info(f"unlabeled={len(unlab)} rows, fields={unlab.column_names}")
    return lab, unlab


def build_splits(cfg, labeled, logger=None):
    """Split pqa_labeled into scored questions and the unanswerable slice.

    The unanswerable slice keeps its questions but its documents are excluded
    from the corpus, so the correct behaviour is abstention.
    """
    n_unans = cfg["data"]["n_unanswerable"]
    ids = list(range(len(labeled)))
    rng = random.Random(cfg["seed"])
    rng.shuffle(ids)
    unans_ids, scored_ids = set(ids[:n_unans]), ids[n_unans:]

    questions = []
    for i in range(len(labeled)):
        row = labeled[i]
        flat, sections = _flatten_context(row["context"])
        questions.append({
            "qid": f"L{i:04d}",
            "pubid": str(row.get("pubid", i)),
            "question": row["question"],
            "final_decision": row.get("final_decision", ""),
            "long_answer": row.get("long_answer", ""),
            "gold_doc_id": f"lab-{i:04d}",
            "gold_text": flat,
            "gold_sections": sections,
            "split": "unanswerable" if i in unans_ids else "scored",
        })
    if logger:
        logger.info(
            f"splits: scored={len(scored_ids)} unanswerable={len(unans_ids)} "
            f"(seed={cfg['seed']})"
        )
    return questions


def build_corpus(cfg, questions, unlabeled, logger=None):
    """Corpus = gold docs of scored questions + distractors from pqa_unlabeled.

    SEAM 1 enforced here: `unanswerable` questions contribute no document.
    """
    docs = []
    for q in questions:
        if q["split"] != "scored":
            continue
        docs.append({
            "doc_id": q["gold_doc_id"], "source": "labeled",
            "pubid": q["pubid"], "text": q["gold_text"],
            "sections": q["gold_sections"],
        })

    n_dist = min(cfg["data"]["n_distractor_docs"], len(unlabeled))
    idx = list(range(len(unlabeled)))
    random.Random(cfg["seed"] + 1).shuffle(idx)
    for j in idx[:n_dist]:
        row = unlabeled[j]
        flat, sections = _flatten_context(row["context"])
        if not flat:
            continue
        docs.append({
            "doc_id": f"unlab-{j:05d}", "source": "unlabeled",
            "pubid": str(row.get("pubid", j)), "text": flat, "sections": sections,
        })

    held = {q["gold_doc_id"] for q in questions if q["split"] == "unanswerable"}
    leaked = held & {d["doc_id"] for d in docs}
    assert not leaked, f"SEAM 1 violated: held-out docs in corpus: {sorted(leaked)[:5]}"
    if logger:
        logger.info(f"corpus: {len(docs)} docs ({len(docs) - n_dist} gold + {n_dist} distractor)")
    return docs


def write_jsonl(path, rows):
    ensure_dirs()
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


QUESTIONS_PATH = DATA / "questions.jsonl"
CORPUS_PATH = DATA / "corpus.jsonl"
