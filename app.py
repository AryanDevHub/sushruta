"""Phase 4 — Oncology Evidence-Grounded RAG & Evaluation Research Dashboard."""

import json
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from agent import GroqStructuredCaller, HybridRetriever, SelfCorrectingRAG
from biomed_rag import data
from biomed_rag.config import DATA, INDEX, ROOT, load_config
from biomed_rag.retrieval import BM25Index, DenseIndex

RESULTS_DIR = ROOT / "results"
GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]
VERIFIER_MODEL = "openai/gpt-oss-120b"

st.set_page_config(
    page_title="Oncology Evidence-Grounded RAG",
    page_icon="🧬",
    layout="wide",
)

st.error(
    "**RESEARCH PROTOTYPE ONLY — NOT A DIAGNOSTIC OR CLINICAL TOOL.** "
    "Outputs are for oncology literature retrieval and evaluation research only. "
    "Do not use for medical advice, diagnosis, or treatment decisions. See `DISCLAIMER.md`."
)
st.title("Oncology Evidence-Grounded RAG & Evaluation System")


@st.cache_resource(show_spinner="Loading oncology corpus & hybrid retriever...")
def load_retriever(chunks_path: str, use_dense: bool = True):
    cfg = load_config()
    p = Path(chunks_path)
    if not p.exists():
        p = INDEX / "chunks.jsonl"
    chunks = data.read_jsonl(p)
    bm25 = BM25Index().build(chunks)
    dense = None
    if use_dense:
        try:
            model, used = DenseIndex.load_encoder(
                cfg["retrieval"]["encoder"],
                fallback=cfg["retrieval"].get("encoder_fallback"),
            )
            dense = DenseIndex(used, model=model).build(chunks)
        except Exception:  # noqa: BLE001
            dense = None
    agent_cfg = cfg.get("agent", {})
    retriever = HybridRetriever(
        bm25=bm25,
        dense=dense,
        rrf_k=agent_cfg.get("rrf_k", 60),
        bm25_weight=agent_cfg.get("bm25_weight", 0.5),
        dense_weight=agent_cfg.get("dense_weight", 0.5),
    )
    return cfg, chunks, retriever, dense is not None


with st.sidebar:
    st.header("Configuration")
    selected_model = st.selectbox("Groq Model", GROQ_MODELS, index=0)
    chunks_file = st.text_input(
        "Chunks JSONL path",
        value=str(DATA / "oncology_chunks.jsonl"),
    )
    use_dense = st.checkbox("Enable Dense (FAISS) + BM25 Hybrid", value=True)
    api_key_input = st.text_input(
        "GROQ_API_KEY (optional if set in env)",
        type="password",
        value="",
    )
    effective_key = api_key_input.strip() or os.environ.get("GROQ_API_KEY", "")


tab1, tab2 = st.tabs(["Tab 1: Oncology Literature Q&A", "Tab 2: Evaluation & Failure Analysis"])

with tab1:
    question = st.text_input(
        "Ask an oncology literature question",
        placeholder="e.g., Does adjuvant osimertinib improve survival in resected EGFR-mutated NSCLC?",
    )
    if question:
        if not effective_key:
            st.warning("Provide `GROQ_API_KEY` in the sidebar or environment to run live queries.")
            st.stop()
        try:
            cfg, chunks, retriever, dense_active = load_retriever(chunks_file, use_dense=use_dense)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to load chunks/retriever: {exc}")
            st.stop()

        agent_cfg = cfg.get("agent", {})
        with st.spinner(f"Running LangGraph self-correcting RAG ({selected_model})..."):
            caller = GroqStructuredCaller(
                model=selected_model, temperature=0.0, api_key=effective_key
            )
            verifier_caller = (
                caller
                if selected_model == VERIFIER_MODEL
                else GroqStructuredCaller(
                    model=VERIFIER_MODEL, temperature=0.0, api_key=effective_key
                )
            )
            rag = SelfCorrectingRAG(
                retriever=retriever,
                generator_llm=caller,
                verifier_llm=verifier_caller,
                rewriter_llm=caller,
                k=agent_cfg.get("k", cfg["retrieval"]["k"]),
                max_retries=agent_cfg.get("max_retries", 2),
            )
            result = rag.run(question)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Status", "Abstained" if result.abstained else "Verified Answer")
        m2.metric("Retries", result.retry_count)
        m3.metric("Latency (ms)", f"{result.latency_ms:.0f}")
        m4.metric("Tokens / Cost", f"{result.total_tokens} / ${result.cost_usd:.5f}")

        if result.abstained:
            st.warning(
                f"**Abstained:** {result.answer_text}\n\n"
                f"*Reason:* {result.abstain_reason or 'Insufficient verified evidence.'}"
            )
        else:
            st.subheader("Verified Answer")
            st.write(result.answer_text)

            st.subheader("Inline Citations & Provenance")
            for idx, cit in enumerate(result.citations, start=1):
                title = cit.get("source_title") or cit.get("doc_id") or cit["chunk_id"]
                pub_date = cit.get("publication_date") or "n/a"
                status = "exact quote resolved" if cit.get("resolved") else "quote unresolved"
                header = f"[{idx}] {title} ({pub_date}) — {cit['chunk_id']} [{status}]"
                with st.expander(header, expanded=(idx == 1)):
                    st.markdown(f"**Claim:** {cit['sentence']}")
                    st.markdown(f"**Exact Quote:** > {cit.get('quote', '')}")
                    if cit.get("section_heading"):
                        st.caption(f"Section: {cit['section_heading']} | Publication Date: {pub_date}")
                    if cit.get("url"):
                        st.markdown(f"**Source URL:** [{cit['url']}]({cit['url']})")

        st.subheader("Agent Execution Trace")
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            with st.expander(f"1. Retrieved Chunks ({len(result.retrieved)})", expanded=False):
                st.caption(
                    f"Retriever: {'Hybrid (BM25 + Dense RRF)' if dense_active else 'BM25'} | "
                    f"Query history: {' -> '.join(result.query_history)}"
                )
                for c in result.retrieved:
                    st.markdown(f"**`{c['chunk_id']}`** (score={c.get('score', 0):.4f})")
                    st.write(c.get("chunk_text") or c.get("text") or "")

            with st.expander(f"2. Draft Claims ({len(result.draft_claims)})", expanded=False):
                for idx, dc in enumerate(result.draft_claims):
                    st.markdown(f"- **[{idx}]** `{dc.chunk_id}`: {dc.statement}")
                    if dc.exact_quote:
                        st.caption(f'Quote: "{dc.exact_quote}"')

        with t_col2:
            with st.expander(f"3. Verification Judge Result ({len(result.verifications)})", expanded=True):
                for v in result.verifications:
                    badge = "PASS" if v.entailed else "FAIL"
                    st.markdown(
                        f"- **[{v.claim_index}] `{v.chunk_id}` — {badge}** "
                        f"(quote_resolved={v.quote_resolved}): {v.reason}"
                    )

            with st.expander("4. Retry / Abstention & Telemetry Trace", expanded=False):
                st.json({"trace": result.trace, "telemetry": [t.model_dump() for t in result.telemetry]})


with tab2:
    comp_path = RESULTS_DIR / "model_comparison.csv"
    preds_path = RESULTS_DIR / "detailed_predictions.json"

    if not comp_path.exists():
        st.info(
            "No benchmark results found at `results/model_comparison.csv` yet. "
            "Run `python src/eval/run_benchmark.py` to generate multi-model metrics."
        )
    else:
        df_comp = pd.read_csv(comp_path)
        st.subheader("Multi-Model Comparison")
        st.dataframe(df_comp, use_container_width=True)

        metric_cols = [
            c
            for c in [
                "faithfulness",
                "answer_relevance",
                "citation_correctness",
                "abstention_accuracy",
                "recall_at_k",
                "mrr",
            ]
            if c in df_comp.columns
        ]
        if metric_cols:
            melted = df_comp.melt(id_vars=["model"], value_vars=metric_cols, var_name="metric", value_name="score")
            chart = (
                alt.Chart(melted)
                .mark_bar()
                .encode(
                    x=alt.X("metric:N", title="Metric"),
                    y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
                    color="model:N",
                    xOffset="model:N",
                    tooltip=["model", "metric", "score"],
                )
                .properties(height=340)
            )
            st.altair_chart(chart, use_container_width=True)

        if "p50_latency_ms" in df_comp.columns and "cost_per_query_usd" in df_comp.columns:
            lat_chart = (
                alt.Chart(df_comp)
                .mark_circle(size=180)
                .encode(
                    x=alt.X("p50_latency_ms:Q", title="p50 Latency (ms)"),
                    y=alt.Y("faithfulness:Q", scale=alt.Scale(domain=[0, 1]), title="Faithfulness"),
                    color="model:N",
                    tooltip=["model", "p50_latency_ms", "p95_latency_ms", "cost_per_query_usd", "avg_tokens_per_query"],
                )
                .properties(height=300, title="Latency vs. Faithfulness Tradeoff")
            )
            st.altair_chart(lat_chart, use_container_width=True)

    st.subheader("Failure Analysis")
    if not preds_path.exists():
        st.info("No detailed predictions found at `results/detailed_predictions.json` yet.")
    else:
        with open(preds_path, encoding="utf-8") as f:
            preds = json.load(f)
        rows = []
        for p in preds:
            j = p.get("judge") or {}
            gold_cids = set(p.get("ground_truth_chunk_ids") or [])
            ret_cids = {c.get("chunk_id") for c in (p.get("retrieved") or [])}
            retrieval_miss = bool(gold_cids) and not bool(gold_cids & ret_cids)
            rows.append({
                "qid": p.get("qid"),
                "model": p.get("model"),
                "answerable": p.get("answerable", True),
                "abstained": p.get("abstained", False),
                "retry_count": p.get("retry_count", 0),
                "retrieval_miss": retrieval_miss,
                "judge_label": j.get("judge_label", ""),
                "hallucinated": j.get("hallucinated", False),
                "faithfulness": j.get("faithfulness", None),
                "answer_relevance": j.get("answer_relevance", None),
                "question": p.get("question", ""),
                "answer_text": p.get("answer_text", ""),
                "judge_rationale": j.get("rationale", ""),
            })
        df_preds = pd.DataFrame(rows)
        if not df_preds.empty:
            f1, f2 = st.columns(2)
            models_avail = ["All"] + sorted(df_preds["model"].dropna().unique().tolist())
            sel_m = f1.selectbox("Filter by model", models_avail)
            failure_filter = f2.selectbox(
                "Failure mode filter",
                [
                    "All Failed / Abstained",
                    "Judge Failed",
                    "Hallucinated",
                    "Over-Abstention (Answerable & Abstained)",
                    "Missed Abstention (Unanswerable & Not Abstained)",
                    "Retrieval Miss",
                ],
            )
            sub = df_preds.copy()
            if sel_m != "All":
                sub = sub[sub["model"] == sel_m]
            if failure_filter == "All Failed / Abstained":
                sub = sub[(sub["judge_label"] == "fail") | (sub["abstained"] == True)]  # noqa: E712
            elif failure_filter == "Judge Failed":
                sub = sub[sub["judge_label"] == "fail"]
            elif failure_filter == "Hallucinated":
                sub = sub[sub["hallucinated"] == True]  # noqa: E712
            elif failure_filter == "Over-Abstention (Answerable & Abstained)":
                sub = sub[(sub["answerable"] == True) & (sub["abstained"] == True)]  # noqa: E712
            elif failure_filter == "Missed Abstention (Unanswerable & Not Abstained)":
                sub = sub[(sub["answerable"] == False) & (sub["abstained"] == False)]  # noqa: E712
            elif failure_filter == "Retrieval Miss":
                sub = sub[sub["retrieval_miss"] == True]  # noqa: E712

            st.caption(f"Showing {len(sub)} of {len(df_preds)} predictions")
            st.dataframe(sub, use_container_width=True)
