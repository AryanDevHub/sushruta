# Sushruta — Oncology Evidence-Grounded RAG & Evaluation System

> **Research Prototype Only — Not a Diagnostic or Clinical Tool.** See [DISCLAIMER.md](DISCLAIMER.md) before running or inspecting outputs.

**Sushruta** upgrades `biomed-rag` into an **Oncology Evidence-Grounded RAG & Evaluation System** with public oncology literature ingestion (PubMed Central Open Access & NCI PDQ), a LangGraph self-correcting verification workflow with strict Pydantic structured outputs, multi-model Groq benchmarking + human alignment, and a FastAPI + React clinical-research workstation.

---

## Architecture

```text
PubMed Central Open Access (NCBI E-utilities JATS XML) + NCI PDQ (RSS/HTML)
        │
        ▼
Section-Aware Chunking (512 tokens, char offsets + provenance metadata)
        │  doc_id, source_title, url, publication_date, section_heading
        ▼
Hybrid Retriever (BM25Okapi + S-PubMedBert-MS-MARCO FAISS via RRF, k=5)
        │
        ▼
LangGraph Self-Correcting Agent (Pydantic Structured Outputs)
  01 Retrieve ──► 02 Generate (ClaimItem: statement + chunk_id + exact_quote)
                        │
                        ▼
                  03 Verify Claims (openai/gpt-oss-120b, temp=0 + span check)
                        │
          ┌─────────────┴─────────────┐
          │ any failed & retry < 2    │ all verified OR retries exhausted
          ▼                           ▼
   Rewrite Query ──► Retrieve    04 Grounded Answer [n]  OR  Strict Abstain
```

---

## Repository Structure

- `src/biomed_rag/` — Core retrieval (`DenseIndex`, `BM25Index`), span-level citation resolution (`cite.py`), chunking, and separated metrics (`metrics.py`).
- `src/ingestion/` — **Phase 1:** Public oncology literature fetcher (`oncology_fetcher.py`), Pydantic models (`models.py`), and metadata-preserving chunker (`chunker.py`).
- `src/agent/` — **Phase 2:** Hybrid RRF retriever (`hybrid_retriever.py`), Groq structured-output caller with `tenacity` 429 retries & telemetry (`groq_client.py`), Pydantic schemas (`schemas.py`), and LangGraph state machine (`graph.py`).
- `src/eval/` — **Phase 3:** Gold Q&A generator (`generate_gold_qa.py`), retrieval/LLM-as-a-Judge/systems metrics (`metrics_eval.py`), multi-model Groq benchmark (`run_benchmark.py`), and Cohen's Kappa human alignment (`human_agreement.py`).
- `api.py` & `frontend/` — **Phase 4:** FastAPI backend + React (Vite, TypeScript, Tailwind CSS, Framer Motion) clinical-research workstation with an Evidence Synthesis view (live stepper + 380px slide-over Evidence Inspector Drawer) and an Evaluation & Failure-Mode Explorer view.

---

## Evaluation Dry Run (Groq, `limit=5`)

Measured on a 5-question dry run (`4` answerable + `1` unanswerable) from `data/oncology_gold_qa.json` with `openai/gpt-oss-120b` (`temperature=0.0`) as both Verifier and LLM-as-a-Judge (`results/model_comparison.csv`):

| Model | Recall@5 | MRR | Faithfulness | Answer Relevance | Span Resolved | Abstention Acc | p50 Latency | Cost / Query |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `openai/gpt-oss-120b` | 0.750 | 0.425 | 1.000 | 0.800 | 1.000 | 1.000 | 26,268 ms | $0.00244 |
| `openai/gpt-oss-20b` | 1.000 | 0.488 | 1.000 | 0.800 | 0.667 | 1.000 | 8,158 ms | $0.00084 |
| `qwen/qwen3.8-27b` | 1.000 | 0.508 | 1.000 | 0.800 | 0.875 | 1.000 | 8,617 ms | $0.00507 |

---

## Quick Start

### 1. Environment & Dependencies
```bash
pip install -e .
cd frontend && npm install && cd ..
```
Create a `.env` file at the project root:
```env
GROQ_API_KEY=your_groq_api_key
```

### 2. Phase 1 — Ingest Oncology Corpus
```bash
python scripts/ingest_oncology.py --max-docs 40
```

### 3. Phase 3 — Generate Gold Dataset & Run Benchmark
```bash
python src/eval/generate_gold_qa.py --n-answerable 95 --n-unanswerable 25
python src/eval/run_benchmark.py
python src/eval/human_agreement.py --csv results/human_review_sample.csv
```

### 4. Phase 4 — Launch FastAPI + React Workstation
```bash
# Terminal 1: Backend API
python -m uvicorn api:app --host 127.0.0.1 --port 8000

# Terminal 2: Frontend
cd frontend && npm run dev
```
Open **`http://localhost:5173`** in your browser.

### 5. Run Tests
```bash
pytest -v
```
