"""FastAPI backend for the Oncology Evidence-Grounded RAG Workstation."""

import csv
import json
import os
import sys
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from agent import GroqStructuredCaller, HybridRetriever, SelfCorrectingRAG
from biomed_rag import data
from biomed_rag.config import DATA, INDEX, ROOT, load_config
from biomed_rag.retrieval import BM25Index, DenseIndex

GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]
VERIFIER_MODEL = "openai/gpt-oss-120b"
RESULTS_DIR = ROOT / "results"

app = FastAPI(title="Oncology Evidence-Grounded RAG API", version="0.2.0")
_raw_origins = os.environ.get("ALLOWED_ORIGINS", "*").strip()
if _raw_origins == "*":
    _allow_origins = ["*"]
    _allow_credentials = False
else:
    _parsed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]
    if "https://vercel.app" not in _parsed_origins:
        _parsed_origins.append("https://vercel.app")
    _allow_origins = _parsed_origins
    _allow_credentials = True

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allow_origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


class _RuntimeState:
    def __init__(self) -> None:
        self.cfg = load_config()
        chunks_path = DATA / "oncology_chunks.jsonl"
        if not chunks_path.exists():
            chunks_path = INDEX / "chunks.jsonl"
        self.chunks = data.read_jsonl(chunks_path) if chunks_path.exists() else []
        self.bm25 = BM25Index().build(self.chunks) if self.chunks else None
        self.dense: Optional[DenseIndex] = None
        self.dense_loading = False
        self._lock = threading.Lock()

    def start_dense_background(self) -> None:
        if not self.chunks or self.dense is not None or self.dense_loading:
            return

        def _load():
            with self._lock:
                if self.dense is not None:
                    return
                self.dense_loading = True
            try:
                enc = self.cfg["retrieval"]["encoder"]
                fb = self.cfg["retrieval"].get("encoder_fallback")
                model, used = DenseIndex.load_encoder(enc, fallback=fb)
                dense = DenseIndex(used, model=model).build(self.chunks)
                self.dense = dense
            except Exception:  # noqa: BLE001
                self.dense = None
            finally:
                self.dense_loading = False

        threading.Thread(target=_load, daemon=True).start()

    def get_retriever(self, use_dense: bool = True) -> HybridRetriever:
        if self.bm25 is None:
            raise HTTPException(status_code=503, detail="Oncology corpus chunks are not loaded.")
        agent_cfg = self.cfg.get("agent", {})
        return HybridRetriever(
            bm25=self.bm25,
            dense=self.dense if use_dense else None,
            rrf_k=agent_cfg.get("rrf_k", 60),
            bm25_weight=agent_cfg.get("bm25_weight", 0.5),
            dense_weight=agent_cfg.get("dense_weight", 0.5),
        )


_state = _RuntimeState()


@app.on_event("startup")
def _on_startup() -> None:
    _state.start_dense_background()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3)
    model: str = Field(default="openai/gpt-oss-120b")
    use_dense: bool = True


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "chunks_count": len(_state.chunks),
        "bm25_ready": _state.bm25 is not None,
        "dense_ready": _state.dense is not None,
        "dense_loading": _state.dense_loading,
        "models": GROQ_MODELS,
        "verifier_model": VERIFIER_MODEL,
        "has_groq_key": bool(os.environ.get("GROQ_API_KEY")),
    }


@app.post("/api/query")
def query_rag(req: QueryRequest) -> dict:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(status_code=400, detail="GROQ_API_KEY is not configured in environment.")
    if req.model not in GROQ_MODELS:
        raise HTTPException(status_code=400, detail=f"Unsupported model: {req.model}")

    retriever = _state.get_retriever(use_dense=req.use_dense)
    agent_cfg = _state.cfg.get("agent", {})
    caller = GroqStructuredCaller(model=req.model, temperature=0.0, api_key=api_key)
    verifier = (
        caller
        if req.model == VERIFIER_MODEL
        else GroqStructuredCaller(model=VERIFIER_MODEL, temperature=0.0, api_key=api_key)
    )
    rag = SelfCorrectingRAG(
        retriever=retriever,
        generator_llm=caller,
        verifier_llm=verifier,
        rewriter_llm=caller,
        k=agent_cfg.get("k", _state.cfg["retrieval"]["k"]),
        max_retries=agent_cfg.get("max_retries", 2),
    )
    result = rag.run(req.question)
    return {
        **result.model_dump(),
        "retriever_mode": "hybrid" if (req.use_dense and _state.dense is not None) else "bm25",
    }


@app.get("/api/evaluation")
def get_evaluation() -> dict:
    comp_path = RESULTS_DIR / "model_comparison.csv"
    metrics_path = RESULTS_DIR / "metrics.json"
    preds_path = RESULTS_DIR / "detailed_predictions.json"

    comparison: list[dict] = []
    if comp_path.exists():
        with open(comp_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                parsed = {}
                for k, v in row.items():
                    if k == "model":
                        parsed[k] = v
                    else:
                        try:
                            parsed[k] = float(v) if "." in v else int(v)
                        except (ValueError, TypeError):
                            parsed[k] = v
                comparison.append(parsed)

    metrics_data = {}
    if metrics_path.exists():
        with open(metrics_path, encoding="utf-8") as f:
            metrics_data = json.load(f)

    predictions = []
    if preds_path.exists():
        with open(preds_path, encoding="utf-8") as f:
            predictions = json.load(f)

    return {
        "comparison": comparison,
        "metrics": metrics_data,
        "predictions": predictions,
    }
