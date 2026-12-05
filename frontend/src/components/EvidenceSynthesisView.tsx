import React, { useState } from "react";
import { motion } from "framer-motion";
import { ArrowRight, AlertTriangle, RotateCcw, ShieldAlert } from "lucide-react";
import { API_BASE } from "../config";
import type { CitationItem, QueryResponse } from "../types";
import { AgentAvatar, JudgeBadge } from "./icons/AgentAvatar";
import { EmptyLiteratureIllustration } from "./icons/EmptyLiteratureIllustration";
import { SourceBadge } from "./icons/SourceBadges";
import { PipelineStepper } from "./PipelineStepper";
import { EvidenceDrawer } from "./EvidenceDrawer";

interface EvidenceSynthesisViewProps {
  selectedModel: string;
  denseReady: boolean;
  externalQuery?: string;
  onClearExternalQuery?: () => void;
}

const TRANSITION = { type: "spring" as const, stiffness: 400, damping: 32 };

export const EvidenceSynthesisView: React.FC<EvidenceSynthesisViewProps> = ({
  selectedModel,
  denseReady,
  externalQuery,
  onClearExternalQuery,
}) => {
  const [question, setQuestion] = useState("");
  const [useDense, setUseDense] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [activeCit, setActiveCit] = useState<{ item: CitationItem; index: number } | null>(null);

  React.useEffect(() => {
    if (externalQuery) {
      setQuestion(externalQuery);
      onClearExternalQuery?.();
    }
  }, [externalQuery, onClearExternalQuery]);

  async function handleSubmit(e?: React.FormEvent) {
    e?.preventDefault();
    const q = question.trim();
    if (!q || loading) return;
    setLoading(true);
    setError(null);
    setActiveCit(null);
    try {
      const resp = await fetch(`${API_BASE}/api/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, model: selectedModel, use_dense: useDense }),
      });
      if (!resp.ok) {
        const errBody = await resp.json().catch(() => ({}));
        throw new Error(errBody.detail || `HTTP ${resp.status}`);
      }
      const data: QueryResponse = await resp.json();
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Query failed");
    } finally {
      setLoading(false);
    }
  }

  const chunkMap = React.useMemo(() => {
    const map = new Map<string, QueryResponse["retrieved"][number]>();
    result?.retrieved.forEach((c) => map.set(c.chunk_id, c));
    return map;
  }, [result]);

  return (
    <div className="relative flex-1 flex flex-col min-w-0">
      <div className={`flex-1 overflow-y-auto transition-all ${activeCit ? "lg:mr-[380px]" : ""}`}>
        <div className="max-w-[960px] mx-auto px-6 py-6 space-y-6">
          {/* Query Input Bar */}
          <form onSubmit={handleSubmit} className="bg-[#FFFFFF] border border-[#E4E4E7] rounded-md p-3 space-y-3">
            <div className="flex items-center justify-between">
              <label htmlFor="onco-query" className="text-xs font-semibold uppercase tracking-wider text-[#52525B]">
                Clinical Literature Inquiry
              </label>
              <label className="inline-flex items-center gap-2 text-xs text-[#52525B] cursor-pointer">
                <input
                  type="checkbox"
                  checked={useDense}
                  onChange={(e) => setUseDense(e.target.checked)}
                  className="accent-[#0F766E] rounded"
                />
                <span>Hybrid BM25 + Dense</span>
                {!denseReady && useDense && (
                  <span className="tabular-mono text-[10px] text-[#B45309]">(Dense warming up)</span>
                )}
              </label>
            </div>

            <div className="flex flex-col sm:flex-row gap-2">
              <input
                id="onco-query"
                type="text"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Ask a grounded oncology question (e.g., risk factors, trial outcomes, or test abstention)..."
                className="flex-1 bg-[#FAFAF9] border border-[#E4E4E7] rounded px-3 py-2 text-sm text-[#18181B] placeholder:text-[#71717A] focus:outline-none focus:border-[#0F766E]"
              />
              <button
                type="submit"
                disabled={loading || question.trim().length < 3}
                className="inline-flex items-center justify-center gap-2 px-4 py-2 rounded bg-[#0F766E] text-white text-sm font-medium hover:bg-[#0D655E] active:scale-[0.98] disabled:opacity-50 transition-all"
              >
                <span>{loading ? "Synthesizing..." : "Synthesize"}</span>
                <ArrowRight className="w-4 h-4" />
              </button>
            </div>
          </form>

          {/* Live Agent Pipeline Stepper */}
          <PipelineStepper loading={loading} result={result} />

          {error && (
            <div className="border border-[#BE123C]/40 bg-[#FFF1F2] text-[#BE123C] rounded-md px-4 py-3 text-sm">
              {error}
            </div>
          )}

          {/* Empty State */}
          {!result && !loading && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ duration: 0.18 }}
              className="bg-[#FFFFFF] border border-[#E4E4E7] rounded-md p-8 flex flex-col md:flex-row items-center gap-8"
            >
              <EmptyLiteratureIllustration className="w-52 h-36 shrink-0" />
              <div className="space-y-3">
                <div className="flex items-center gap-2">
                  <AgentAvatar className="w-6 h-6" />
                  <h2 className="text-base font-semibold text-[#18181B]">
                    Evidence-Grounded Oncology Synthesis
                  </h2>
                </div>
                <p className="text-sm text-[#52525B] leading-relaxed max-w-[54ch]">
                  Every synthesized statement is paired with a verbatim span citation and checked
                  by an independent <span className="tabular-mono text-xs">openai/gpt-oss-120b</span>{" "}
                  entailment judge. Unsupported claims trigger query rewrites or strict abstention.
                </p>
                <div className="flex flex-wrap gap-2 pt-1">
                  <button
                    type="button"
                    onClick={() =>
                      setQuestion(
                        "What were the main findings on undergraduate oncology education in Sudanese public medical schools?"
                      )
                    }
                    className="text-xs px-2.5 py-1.5 rounded border border-[#E4E4E7] bg-[#FAFAF9] hover:border-[#0F766E] text-[#18181B] transition-colors"
                  >
                    Sample: Oncology education findings
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      setQuestion(
                        "What is the exact pediatric phase I maximum tolerated dose of investigational drug XYZ-999 in refractory osteosarcoma?"
                      )
                    }
                    className="text-xs px-2.5 py-1.5 rounded border border-[#E4E4E7] bg-[#FAFAF9] hover:border-[#BE123C] text-[#18181B] transition-colors"
                  >
                    Sample: Out-of-scope abstention test
                  </button>
                </div>
              </div>
            </motion.div>
          )}

          {/* Synthesized Findings / Abstention */}
          {result && !loading && (
            <motion.div
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              transition={TRANSITION}
              className="space-y-5"
            >
              {result.retry_count > 0 && (
                <div className="flex items-start gap-2.5 border border-[#B45309]/35 bg-[#FFFBEB] rounded-md px-3.5 py-2.5 text-xs text-[#B45309]">
                  <RotateCcw className="w-4 h-4 shrink-0 mt-0.5" />
                  <div>
                    <span className="font-semibold">
                      Self-Correction Triggered ({result.retry_count} query rewrite
                      {result.retry_count > 1 ? "s" : ""}):
                    </span>{" "}
                    <span className="tabular-mono">{result.query_history.join(" -> ")}</span>
                  </div>
                </div>
              )}

              {result.abstained ? (
                <div className="bg-[#FFFFFF] border border-[#BE123C]/40 rounded-md p-5 space-y-2">
                  <div className="flex items-center gap-2 text-[#BE123C]">
                    <ShieldAlert className="w-5 h-5" />
                    <h2 className="text-sm font-semibold uppercase tracking-wider">
                      Abstained — Insufficient Grounded Evidence
                    </h2>
                  </div>
                  <p className="font-serif text-lg text-[#18181B] leading-relaxed">
                    {result.answer_text}
                  </p>
                  {result.abstain_reason && (
                    <p className="text-xs text-[#52525B] pt-1">
                      <span className="font-semibold">Judge / System Reason:</span>{" "}
                      {result.abstain_reason}
                    </p>
                  )}
                </div>
              ) : (
                <div className="bg-[#FFFFFF] border border-[#E4E4E7] rounded-md p-6 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E4E4E7] pb-3">
                    <div className="flex items-center gap-2.5">
                      <AgentAvatar className="w-7 h-7" />
                      <div>
                        <h2 className="text-sm font-semibold text-[#18181B]">
                          Synthesized Clinical Findings
                        </h2>
                        <p className="text-[11px] text-[#71717A]">
                          Click any citation pill to inspect the verbatim source span
                        </p>
                      </div>
                    </div>
                    <div className="flex items-center gap-3 tabular-mono text-[11px] text-[#52525B]">
                      <span>{result.latency_ms.toFixed(0)} ms</span>
                      <span>{result.total_tokens} tok</span>
                      <span>${result.cost_usd.toFixed(5)}</span>
                    </div>
                  </div>

                  {/* Newsreader serif strictly for synthesized clinical findings */}
                  <div className="font-serif text-[17px] leading-[1.7] text-[#18181B] space-y-2.5">
                    {result.citations.map((cit, idx) => {
                      const num = idx + 1;
                      const isSelected = activeCit?.index === num;
                      return (
                        <span key={`${cit.chunk_id}-${idx}`} className="inline">
                          <span>{cit.sentence} </span>
                          <button
                            type="button"
                            onClick={() => setActiveCit({ item: cit, index: num })}
                            className={`tabular-mono inline-flex items-center align-baseline text-[11px] font-semibold px-1.5 py-0.5 rounded border mr-1.5 transition-colors ${
                              isSelected
                                ? "bg-[#0F766E] text-white border-[#0F766E]"
                                : cit.resolved
                                ? "bg-[#F0FDFA] text-[#0F766E] border-[#99F6E4] hover:bg-[#CCFBF1]"
                                : "bg-[#FFFBEB] text-[#B45309] border-[#FDE68A]"
                            }`}
                          >
                            [{num}]
                          </button>
                        </span>
                      );
                    })}
                  </div>

                  {/* Compact Provenance Strip */}
                  <div className="border-t border-[#E4E4E7] pt-3 flex flex-wrap gap-2">
                    {result.citations.map((cit, idx) => {
                      const chunk = chunkMap.get(cit.chunk_id);
                      return (
                        <button
                          key={`chip-${cit.chunk_id}-${idx}`}
                          type="button"
                          onClick={() => setActiveCit({ item: cit, index: idx + 1 })}
                          className="inline-flex items-center gap-1.5 px-2 py-1 rounded border border-[#E4E4E7] bg-[#FAFAF9] hover:border-[#0F766E] text-[11px] text-[#18181B] transition-colors"
                        >
                          <span className="tabular-mono font-semibold text-[#0F766E]">
                            [{idx + 1}]
                          </span>
                          <SourceBadge source={chunk?.source} docId={cit.doc_id} />
                          <span className="tabular-mono text-[#71717A]">
                            {cit.publication_date || "n/a"}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Verification Judge Ledger */}
              {result.verifications.length > 0 && (
                <div className="bg-[#FFFFFF] border border-[#E4E4E7] rounded-md overflow-hidden">
                  <div className="px-4 py-2.5 border-b border-[#E4E4E7] flex items-center justify-between">
                    <span className="text-xs font-semibold uppercase tracking-wider text-[#52525B]">
                      Verification Judge Ledger
                    </span>
                    <span className="tabular-mono text-[11px] text-[#71717A]">
                      {result.verifications.filter((v) => v.entailed).length}/
                      {result.verifications.length} entailed
                    </span>
                  </div>
                  <div className="divide-y divide-[#E4E4E7]">
                    {result.verifications.map((v) => (
                      <div key={v.claim_index} className="px-4 py-2.5 flex items-start gap-3 text-xs">
                        <JudgeBadge passed={v.entailed} className="w-4 h-4 mt-0.5 shrink-0" />
                        <div className="flex-1 min-w-0 space-y-0.5">
                          <div className="flex items-center gap-2">
                            <span className="tabular-mono text-[11px] text-[#0F766E] font-medium">
                              {v.chunk_id}
                            </span>
                            <span className="text-[11px] text-[#71717A]">
                              {v.quote_resolved ? "exact span" : "paraphrased"}
                            </span>
                          </div>
                          <p className="text-[#18181B]">{v.statement}</p>
                          <p className="text-[11px] text-[#52525B]">{v.reason}</p>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {result.parse_ok === false && (
                <div className="flex items-center gap-2 text-xs text-[#B45309]">
                  <AlertTriangle className="w-4 h-4" />
                  <span>Structured output fallback was triggered on a step.</span>
                </div>
              )}
            </motion.div>
          )}
        </div>
      </div>

      {/* 380px Slide-over Evidence Inspector Drawer */}
      <EvidenceDrawer
        citation={activeCit?.item ?? null}
        citationIndex={activeCit?.index ?? null}
        chunk={activeCit ? chunkMap.get(activeCit.item.chunk_id) : undefined}
        onClose={() => setActiveCit(null)}
      />
    </div>
  );
};
