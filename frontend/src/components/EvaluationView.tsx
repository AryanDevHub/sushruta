import React, { useEffect, useMemo, useState } from "react";
import { motion } from "framer-motion";
import { ArrowUpDown, Filter } from "lucide-react";
import { API_BASE } from "../config";
import type { DetailedPrediction, EvaluationPayload, ModelComparisonRow } from "../types";

type SortKey = keyof ModelComparisonRow;

const BAR_TRANSITION = { type: "spring" as const, stiffness: 400, damping: 32 };

export const EvaluationView: React.FC = () => {
  const [data, setData] = useState<EvaluationPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [sortKey, setSortKey] = useState<SortKey>("faithfulness");
  const [sortAsc, setSortAsc] = useState(false);
  const [modelFilter, setModelFilter] = useState("All");
  const [failureFilter, setFailureFilter] = useState("All");

  useEffect(() => {
    let active = true;
    fetch(`${API_BASE}/api/evaluation`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((payload: EvaluationPayload) => {
        if (active) setData(payload);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load evaluation");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const sortedComparison = useMemo(() => {
    const rows = [...(data?.comparison || [])];
    rows.sort((a, b) => {
      const av = a[sortKey];
      const bv = b[sortKey];
      if (typeof av === "number" && typeof bv === "number") {
        return sortAsc ? av - bv : bv - av;
      }
      return sortAsc
        ? String(av).localeCompare(String(bv))
        : String(bv).localeCompare(String(av));
    });
    return rows;
  }, [data, sortKey, sortAsc]);

  const filteredPredictions = useMemo(() => {
    const preds = data?.predictions || [];
    return preds.filter((p) => {
      if (modelFilter !== "All" && p.model !== modelFilter) return false;
      const goldSet = new Set(p.ground_truth_chunk_ids || []);
      const retSet = new Set((p.retrieved || []).map((c) => c.chunk_id));
      const retrievalMiss = goldSet.size > 0 && ![...goldSet].some((id) => retSet.has(id));
      if (failureFilter === "All") return true;
      if (failureFilter === "Failed / Abstained") {
        return p.judge?.judge_label === "fail" || p.abstained;
      }
      if (failureFilter === "Hallucinated") return Boolean(p.judge?.hallucinated);
      if (failureFilter === "Over-Abstention") return p.answerable && p.abstained;
      if (failureFilter === "Missed Abstention") return !p.answerable && !p.abstained;
      if (failureFilter === "Retrieval Miss") return retrievalMiss;
      return true;
    });
  }, [data, modelFilter, failureFilter]);

  function toggleSort(key: SortKey) {
    if (sortKey === key) setSortAsc(!sortAsc);
    else {
      setSortKey(key);
      setSortAsc(false);
    }
  }

  if (loading) {
    return (
      <div className="max-w-[1160px] mx-auto px-6 py-8 space-y-4">
        <div className="h-24 bg-[#FFFFFF] border border-[#E4E4E7] rounded-md animate-pulse" />
        <div className="h-64 bg-[#FFFFFF] border border-[#E4E4E7] rounded-md animate-pulse" />
      </div>
    );
  }

  if (error) {
    return (
      <div className="max-w-[1160px] mx-auto px-6 py-8">
        <div className="border border-[#BE123C]/40 bg-[#FFF1F2] text-[#BE123C] rounded-md p-4 text-sm">
          Failed to load evaluation artifacts: {error}
        </div>
      </div>
    );
  }

  const maxLatency = Math.max(
    1,
    ...(data?.comparison || []).map((r) => Number(r.p50_latency_ms) || 0)
  );

  const modelsAvailable = ["All", ...new Set((data?.predictions || []).map((p) => p.model))];

  return (
    <div className="flex-1 overflow-y-auto">
      <div className="max-w-[1160px] mx-auto px-6 py-6 space-y-6">
        {/* Multi-Model Comparison Table */}
        <section className="bg-[#FFFFFF] border border-[#E4E4E7] rounded-md overflow-hidden">
          <div className="px-4 py-3 border-b border-[#E4E4E7] flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-[#18181B]">
                Multi-Model Benchmark Comparison
              </h2>
              <p className="text-[11px] text-[#71717A]">
                Loaded from <span className="tabular-mono">results/model_comparison.csv</span> ·
                Judge: <span className="tabular-mono">openai/gpt-oss-120b</span>
              </p>
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-[#E4E4E7] bg-[#FAFAF9] text-[#52525B]">
                  {(
                    [
                      ["model", "Model"],
                      ["recall_at_k", "Recall@K"],
                      ["mrr", "MRR"],
                      ["faithfulness", "Faithfulness"],
                      ["answer_relevance", "Relevance"],
                      ["citation_resolved_rate", "Span Resolved"],
                      ["abstention_accuracy", "Abstain Acc"],
                      ["p50_latency_ms", "p50 (ms)"],
                      ["avg_tokens_per_query", "Avg Tok"],
                      ["cost_per_query_usd", "Cost/Q ($)"],
                    ] as [SortKey, string][]
                  ).map(([k, label]) => (
                    <th key={k} className="px-3 py-2.5 font-semibold whitespace-nowrap">
                      <button
                        type="button"
                        onClick={() => toggleSort(k)}
                        className="inline-flex items-center gap-1 hover:text-[#18181B]"
                      >
                        <span>{label}</span>
                        <ArrowUpDown className="w-3 h-3 opacity-60" />
                      </button>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E4E4E7]">
                {sortedComparison.map((row, idx) => (
                  <motion.tr
                    key={row.model}
                    initial={{ opacity: 0, y: 4 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ ...BAR_TRANSITION, delay: idx * 0.025 }}
                    className="hover:bg-[#FAFAF9]"
                  >
                    <td className="px-3 py-2.5 font-medium text-[#18181B] tabular-mono">
                      {row.model}
                    </td>
                    <td className="px-3 py-2.5 tabular-mono">{row.recall_at_k?.toFixed(3)}</td>
                    <td className="px-3 py-2.5 tabular-mono">{row.mrr?.toFixed(3)}</td>
                    <td className="px-3 py-2.5 tabular-mono text-[#0F766E] font-semibold">
                      {row.faithfulness?.toFixed(3)}
                    </td>
                    <td className="px-3 py-2.5 tabular-mono">{row.answer_relevance?.toFixed(3)}</td>
                    <td className="px-3 py-2.5 tabular-mono">
                      {row.citation_resolved_rate?.toFixed(3)}
                    </td>
                    <td className="px-3 py-2.5 tabular-mono">
                      {row.abstention_accuracy?.toFixed(3)}
                    </td>
                    <td className="px-3 py-2.5 tabular-mono">
                      {Math.round(row.p50_latency_ms)}
                    </td>
                    <td className="px-3 py-2.5 tabular-mono">
                      {Math.round(row.avg_tokens_per_query)}
                    </td>
                    <td className="px-3 py-2.5 tabular-mono">
                      ${row.cost_per_query_usd?.toFixed(5)}
                    </td>
                  </motion.tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Animated Horizontal Metric Bars */}
        <section className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {[
            { title: "Recall@K & MRR", key: "recall_at_k" as const, max: 1, fmt: (v: number) => v.toFixed(2) },
            { title: "Faithfulness & Grounding", key: "faithfulness" as const, max: 1, fmt: (v: number) => v.toFixed(2) },
            { title: "p50 Latency (ms)", key: "p50_latency_ms" as const, max: maxLatency, fmt: (v: number) => `${Math.round(v)}ms` },
          ].map((panel) => (
            <div
              key={panel.title}
              className="bg-[#FFFFFF] border border-[#E4E4E7] rounded-md p-4 space-y-3"
            >
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[#52525B]">
                {panel.title}
              </h3>
              <div className="space-y-2.5">
                {sortedComparison.map((row, idx) => {
                  const val = Number(row[panel.key]) || 0;
                  const pct = Math.min(100, Math.max(4, (val / panel.max) * 100));
                  return (
                    <div key={`${panel.title}-${row.model}`} className="space-y-1">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="tabular-mono text-[#18181B] truncate max-w-[180px]">
                          {row.model}
                        </span>
                        <span className="tabular-mono font-semibold text-[#0F766E]">
                          {panel.fmt(val)}
                        </span>
                      </div>
                      <div className="h-2 bg-[#F4F4F5] rounded-sm overflow-hidden">
                        <motion.div
                          initial={{ scaleX: 0 }}
                          animate={{ scaleX: 1 }}
                          transition={{ ...BAR_TRANSITION, delay: idx * 0.04 }}
                          style={{ width: `${pct}%`, transformOrigin: "left" }}
                          className="h-full bg-[#0F766E] rounded-sm"
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </section>

        {/* Failure-Mode Explorer */}
        <section className="bg-[#FFFFFF] border border-[#E4E4E7] rounded-md overflow-hidden">
          <div className="px-4 py-3 border-b border-[#E4E4E7] flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-[#18181B]">Failure-Mode Explorer</h2>
              <p className="text-[11px] text-[#71717A]">
                Inspecting {filteredPredictions.length} of {data?.predictions.length || 0} predictions
                from <span className="tabular-mono">results/detailed_predictions.json</span>
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Filter className="w-3.5 h-3.5 text-[#71717A]" />
              <select
                value={modelFilter}
                onChange={(e) => setModelFilter(e.target.value)}
                className="text-xs bg-[#FAFAF9] border border-[#E4E4E7] rounded px-2 py-1 text-[#18181B]"
              >
                {modelsAvailable.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
              <select
                value={failureFilter}
                onChange={(e) => setFailureFilter(e.target.value)}
                className="text-xs bg-[#FAFAF9] border border-[#E4E4E7] rounded px-2 py-1 text-[#18181B]"
              >
                {[
                  "All",
                  "Failed / Abstained",
                  "Hallucinated",
                  "Over-Abstention",
                  "Missed Abstention",
                  "Retrieval Miss",
                ].map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="divide-y divide-[#E4E4E7]">
            {filteredPredictions.map((p: DetailedPrediction, idx: number) => {
              const passed = p.judge?.judge_label === "pass";
              return (
                <motion.div
                  key={`${p.model}-${p.qid}`}
                  initial={{ opacity: 0, y: 4 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ ...BAR_TRANSITION, delay: Math.min(idx, 12) * 0.025 }}
                  className="px-4 py-3 space-y-1.5 hover:bg-[#FAFAF9]"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="tabular-mono text-[11px] font-semibold text-[#18181B]">
                        {p.qid}
                      </span>
                      <span className="tabular-mono text-[11px] text-[#52525B]">{p.model}</span>
                      <span
                        className={`text-[10px] font-semibold px-1.5 py-0.5 rounded border ${
                          passed
                            ? "bg-[#F0FDFA] text-[#0F766E] border-[#99F6E4]"
                            : "bg-[#FFF1F2] text-[#BE123C] border-[#FECDD3]"
                        }`}
                      >
                        {passed ? "PASS" : "FAIL"}
                      </span>
                      {p.abstained && (
                        <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded bg-[#FFFBEB] text-[#B45309] border border-[#FDE68A]">
                          ABSTAINED
                        </span>
                      )}
                    </div>
                    <div className="tabular-mono text-[11px] text-[#71717A] flex items-center gap-3">
                      <span>faith={p.judge?.faithfulness?.toFixed(2) ?? "n/a"}</span>
                      <span>rel={p.judge?.answer_relevance?.toFixed(2) ?? "n/a"}</span>
                      <span>{Math.round(p.latency_ms)}ms</span>
                    </div>
                  </div>
                  <p className="text-xs font-medium text-[#18181B]">{p.question}</p>
                  <p className="text-xs text-[#52525B] line-clamp-2">{p.answer_text}</p>
                  {p.judge?.rationale && (
                    <p className="text-[11px] text-[#71717A]">
                      Judge: {p.judge.rationale}
                    </p>
                  )}
                </motion.div>
              );
            })}
          </div>
        </section>
      </div>
    </div>
  );
};
