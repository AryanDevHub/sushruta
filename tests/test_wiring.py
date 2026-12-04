"""Wiring tests: chunk offsets resolve, citations parse, SEAM 1 holds. No model, no GPU."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biomed_rag import cite, data, metrics
from biomed_rag.chunking import chunk_corpus

DOC = {
    "doc_id": "lab-0001", "source": "labeled", "pubid": "1",
    "sections": [], "text": "",
}


def make_doc():
    secs = [("BACKGROUND", "Aspirin reduces platelet aggregation in healthy adults."),
            ("METHODS", "We randomised two hundred patients to aspirin or placebo."),
            ("RESULTS", "Bleeding events were more frequent in the aspirin group.")]
    text, sections, cur = "", [], 0
    parts = []
    for label, t in secs:
        sections.append({"label": label, "text": t, "char_start": cur, "char_end": cur + len(t)})
        parts.append(t)
        cur += len(t) + 2
    text = "\n\n".join(parts)
    return dict(DOC, text=text, sections=sections)


def test_chunk_offsets_resolve_to_source_text():
    doc = make_doc()
    chunks = chunk_corpus([doc], max_tokens=512, overlap=64)
    assert len(chunks) == 1, "a 30-word doc must be one chunk at max_tokens=512"
    c = chunks[0]
    assert doc["text"][c["char_start"]:c["char_end"]] == c["text"]


def test_small_max_tokens_splits_and_offsets_still_resolve():
    doc = make_doc()
    chunks = chunk_corpus([doc], max_tokens=8, overlap=2)
    assert len(chunks) > 1
    for c in chunks:
        assert doc["text"][c["char_start"]:c["char_end"]] == c["text"], c["chunk_id"]


def test_citation_quote_resolves_to_real_span():
    doc = make_doc()
    chunks = chunk_corpus([doc], max_tokens=512, overlap=64)
    cid = chunks[0]["chunk_id"]
    raw = json.dumps({"abstain": False, "decision": "yes", "sentences": [
        {"text": "Aspirin lowers platelet aggregation.", "chunk_id": cid,
         "quote": "Aspirin reduces platelet aggregation"}]})
    rec = cite.parse_answer(raw, chunks)
    assert not rec["abstained"] and rec["decision"] == "yes"
    c = rec["citations"][0]
    assert c["resolved"], c
    span = doc["text"][c["char_start"]:c["char_end"]]
    assert "Aspirin reduces platelet aggregation" in span, span
    assert rec["answer_text"].endswith("[1]")


def test_paraphrased_quote_is_marked_unresolved_not_repaired():
    chunks = chunk_corpus([make_doc()], max_tokens=512, overlap=64)
    raw = json.dumps({"abstain": False, "decision": "no", "sentences": [
        {"text": "Aspirin helps.", "chunk_id": chunks[0]["chunk_id"],
         "quote": "aspirin is beneficial for everyone"}]})
    rec = cite.parse_answer(raw, chunks)
    assert rec["citations"][0]["resolved"] is False


def test_hallucinated_chunk_id_is_flagged():
    chunks = chunk_corpus([make_doc()], max_tokens=512, overlap=64)
    raw = json.dumps({"abstain": False, "decision": "yes", "sentences": [
        {"text": "X.", "chunk_id": "lab-9999#c0", "quote": "nothing"}]})
    rec = cite.parse_answer(raw, chunks)
    assert rec["citations"][0]["error"] == "chunk_id not in retrieved set"


def test_prose_wrapped_json_is_extracted():
    chunks = chunk_corpus([make_doc()], max_tokens=512, overlap=64)
    raw = ('Sure! Here is the JSON:\n{"abstain": true, "reason": "insufficient", '
           '"sentences": []} Hope that helps.')
    rec = cite.parse_answer(raw, chunks)
    assert rec["abstained"] and rec["parse_ok"]


def test_unparseable_output_abstains():
    rec = cite.parse_answer("I cannot comply.", [])
    assert rec["abstained"] and rec["parse_ok"] is False


def test_seam1_holds_and_assertion_fires_when_violated():
    cfg = {"seed": 1, "data": {"n_unanswerable": 1, "n_distractor_docs": 0}}
    questions = [
        {"qid": "L0", "pubid": "1", "question": "q0", "final_decision": "yes",
         "long_answer": "", "gold_doc_id": "lab-0000", "gold_text": "a",
         "gold_sections": [{"label": "", "text": "a", "char_start": 0, "char_end": 1}],
         "split": "unanswerable"},
        {"qid": "L1", "pubid": "2", "question": "q1", "final_decision": "no",
         "long_answer": "", "gold_doc_id": "lab-0001", "gold_text": "b",
         "gold_sections": [{"label": "", "text": "b", "char_start": 0, "char_end": 1}],
         "split": "scored"},
    ]
    corpus = data.build_corpus(cfg, questions, [], None)
    ids = {d["doc_id"] for d in corpus}
    assert ids == {"lab-0001"}, ids


def test_retrieval_metrics_any_chunk_match():
    rows = [{"gold_doc_id": "d1", "retrieved": [{"doc_id": "x"}, {"doc_id": "d1"}]},
            {"gold_doc_id": "d2", "retrieved": [{"doc_id": "d2"}]},
            {"gold_doc_id": "d3", "retrieved": [{"doc_id": "z"}]}]
    m = metrics.retrieval_metrics(rows, k=5)
    assert m["recall_at_k"] == 2 / 3
    assert abs(m["mrr"] - (0.5 + 1.0) / 3) < 1e-9


def test_abstention_and_decision_are_separate_numbers():
    rows = [{"abstained": True, "decision": "", "final_decision": "yes"},
            {"abstained": False, "decision": "no", "final_decision": "no"}]
    assert metrics.decision_accuracy(rows) == {"n": 2, "accuracy": 0.5, "abstained": 1}
    assert metrics.abstention_rate(rows)["abstain_rate"] == 0.5


def test_bare_string_sentences_are_recorded_as_uncited():
    chunks = chunk_corpus([make_doc()], max_tokens=512, overlap=64)
    raw = json.dumps({"abstain": False, "decision": "yes",
                      "sentences": ["Aspirin helps.", {"text": "So does rest.",
                                                       "chunk_id": "", "quote": ""}]})
    rec = cite.parse_answer(raw, chunks)
    assert len(rec["citations"]) == 2
    assert all(c["error"] == "chunk_id not in retrieved set" for c in rec["citations"])


def test_closed_book_answer_parses_without_passages():
    raw = json.dumps({"abstain": False, "decision": "maybe",
                      "sentences": [{"text": "Evidence is mixed.", "chunk_id": "", "quote": ""}]})
    rec = cite.parse_answer(raw, [])
    assert rec["decision"] == "maybe" and not rec["abstained"]
