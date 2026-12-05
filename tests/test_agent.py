"""Phase 2 tests: HybridRetriever + LangGraph self-correcting RAG workflow."""

import builtins
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from agent import HybridRetriever, SelfCorrectingRAG
from biomed_rag.cite import ABSTAIN_TEXT
from biomed_rag.retrieval import DenseIndex, FASTEMBED_DEFAULT_MODEL


CHUNKS = [
    {
        "chunk_id": "PMC100#c0",
        "doc_id": "PMC100",
        "title": "Osimertinib Trial",
        "source_title": "Osimertinib Trial",
        "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC100/",
        "pub_date": "2024-06-15",
        "publication_date": "2024-06-15",
        "section_heading": "Results",
        "text": "Adjuvant osimertinib improved 5-year overall survival in resected EGFR-mutated NSCLC.",
        "chunk_text": "Adjuvant osimertinib improved 5-year overall survival in resected EGFR-mutated NSCLC.",
        "char_start": 0,
        "char_end": 85,
    },
    {
        "chunk_id": "PMC200#c0",
        "doc_id": "PMC200",
        "title": "Chemotherapy Overview",
        "source_title": "Chemotherapy Overview",
        "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC200/",
        "pub_date": "2023-02-01",
        "publication_date": "2023-02-01",
        "section_heading": "Background",
        "text": "Platinum-based chemotherapy remains a backbone for advanced lung cancer without targetable mutations.",
        "chunk_text": "Platinum-based chemotherapy remains a backbone for advanced lung cancer without targetable mutations.",
        "char_start": 0,
        "char_end": 101,
    },
]


class StubBM25:
    def search(self, queries, k=5):
        return [CHUNKS[:k] for _ in queries]


class StubDense:
    def search(self, queries, k=5):
        return [list(reversed(CHUNKS))[:k] for _ in queries]


def test_hybrid_retriever_rrf_fuses_scores():
    retriever = HybridRetriever(bm25=StubBM25(), dense=StubDense(), rrf_k=60)
    hits = retriever.search("osimertinib EGFR", k=2)[0]
    assert len(hits) == 2
    assert all("score" in h for h in hits)
    assert all("bm25_rank" in h and "dense_rank" in h for h in hits)


def test_agent_happy_path_verified_on_first_try():
    retriever = HybridRetriever(bm25=StubBM25(), dense=None)

    def gen_llm(_prompt):
        return json.dumps({
            "abstain": False,
            "decision": "yes",
            "claims": [
                {
                    "statement": "Adjuvant osimertinib improves 5-year overall survival in EGFR-mutated NSCLC.",
                    "chunk_id": "PMC100#c0",
                    "exact_quote": "Adjuvant osimertinib improved 5-year overall survival",
                }
            ],
        })

    def ver_llm(_prompt):
        return json.dumps({
            "verifications": [
                {
                    "claim_index": 0,
                    "chunk_id": "PMC100#c0",
                    "entailed": True,
                    "reason": "Directly stated in passage.",
                }
            ],
            "all_supported": True,
            "summary": "All claims verified.",
        })

    rag = SelfCorrectingRAG(retriever=retriever, generator_llm=gen_llm, verifier_llm=ver_llm)
    res = rag.run("Does adjuvant osimertinib improve survival in EGFR-mutated NSCLC?")
    assert not res.abstained
    assert res.retry_count == 0
    assert res.decision == "yes"
    assert len(res.citations) == 1
    assert res.citations[0]["resolved"] is True
    assert res.citations[0]["url"] == "https://pmc.ncbi.nlm.nih.gov/articles/PMC100/"
    assert res.answer_text.endswith("[1]")


def test_agent_retries_with_query_rewrite_then_succeeds():
    retriever = HybridRetriever(bm25=StubBM25(), dense=None)
    gen_calls = {"n": 0}
    ver_calls = {"n": 0}

    def gen_llm(_prompt):
        gen_calls["n"] += 1
        if gen_calls["n"] == 1:
            return json.dumps({
                "abstain": False,
                "decision": "yes",
                "claims": [
                    {
                        "statement": "Osimertinib cures all lung cancers.",
                        "chunk_id": "PMC100#c0",
                        "exact_quote": "Adjuvant osimertinib improved 5-year overall survival",
                    }
                ],
            })
        return json.dumps({
            "abstain": False,
            "decision": "yes",
            "claims": [
                {
                    "statement": "Adjuvant osimertinib improved 5-year overall survival in resected EGFR-mutated NSCLC.",
                    "chunk_id": "PMC100#c0",
                    "exact_quote": "Adjuvant osimertinib improved 5-year overall survival",
                }
            ],
        })

    def ver_llm(_prompt):
        ver_calls["n"] += 1
        entailed = ver_calls["n"] >= 2
        return json.dumps({
            "verifications": [
                {
                    "claim_index": 0,
                    "chunk_id": "PMC100#c0",
                    "entailed": entailed,
                    "reason": "Supported on retry." if entailed else "Overclaiming cure.",
                }
            ],
            "all_supported": entailed,
        })

    def rewrite_llm(_prompt):
        return json.dumps({
            "rewritten_query": "adjuvant osimertinib resected EGFR-mutated NSCLC survival",
            "rationale": "Narrow to resected EGFR-mutated NSCLC.",
        })

    rag = SelfCorrectingRAG(
        retriever=retriever,
        generator_llm=gen_llm,
        verifier_llm=ver_llm,
        rewriter_llm=rewrite_llm,
        max_retries=2,
    )
    res = rag.run("Does osimertinib help lung cancer?")
    assert not res.abstained
    assert res.retry_count == 1
    assert len(res.query_history) == 2
    assert res.query_history[1] == "adjuvant osimertinib resected EGFR-mutated NSCLC survival"
    assert len(res.claims) == 1


def test_agent_abstains_after_max_retries_when_no_claims_pass():
    retriever = HybridRetriever(bm25=StubBM25(), dense=None)

    def gen_llm(_prompt):
        return json.dumps({
            "abstain": False,
            "decision": "yes",
            "claims": [
                {
                    "statement": "Unsupported claim.",
                    "chunk_id": "PMC100#c0",
                    "exact_quote": "not in text",
                }
            ],
        })

    def ver_llm(_prompt):
        return json.dumps({
            "verifications": [
                {
                    "claim_index": 0,
                    "chunk_id": "PMC100#c0",
                    "entailed": False,
                    "reason": "Not entailed by passage.",
                }
            ],
            "all_supported": False,
        })

    def rewrite_llm(_prompt):
        return json.dumps({"rewritten_query": "refined oncology query", "rationale": "retry"})

    rag = SelfCorrectingRAG(
        retriever=retriever,
        generator_llm=gen_llm,
        verifier_llm=ver_llm,
        rewriter_llm=rewrite_llm,
        max_retries=2,
    )
    res = rag.run("Unsupported question?")
    assert res.abstained is True
    assert res.answer_text == ABSTAIN_TEXT
    assert res.retry_count == 2
    assert res.citations == []


def test_dense_index_falls_back_to_fastembed_when_sentence_transformers_missing(monkeypatch):
    class FakeTextEmbedding:
        def __init__(self, model_name):
            self.model_name = model_name

        def embed(self, texts, batch_size=64):  # noqa: ARG002
            return [np.array([3.0, 4.0], dtype="float32") for _ in texts]

    fake_fastembed = types.SimpleNamespace(TextEmbedding=FakeTextEmbedding)
    monkeypatch.setitem(sys.modules, "fastembed", fake_fastembed)

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("sentence_transformers not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    model, used = DenseIndex.load_encoder("pritamdeka/S-PubMedBert-MS-MARCO")
    assert used == FASTEMBED_DEFAULT_MODEL
    vecs = model.encode(["osimertinib"])
    assert vecs.shape == (1, 2)
    assert abs(float(np.linalg.norm(vecs[0])) - 1.0) < 1e-6
