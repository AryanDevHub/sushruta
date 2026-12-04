import React from "react";
import { motion } from "framer-motion";
import { Check, AlertTriangle, XCircle } from "lucide-react";
import type { QueryResponse } from "../types";

interface PipelineStepperProps {
  loading: boolean;
  result: QueryResponse | null;
}

const TRANSITION = { type: "spring" as const, stiffness: 400, damping: 32 };

export const PipelineStepper: React.FC<PipelineStepperProps> = ({ loading, result }) => {
  const genMs = result?.telemetry
    .filter((t) => t.node === "generate")
    .reduce((acc, t) => acc + t.latency_ms, 0);
  const verMs = result?.telemetry
    .filter((t) => t.node === "verify")
    .reduce((acc, t) => acc + t.latency_ms, 0);
  const totalMs = result?.latency_ms;

  const steps = [
    {
      code: "01",
      label: "Retrieve",
      sub: result ? `${result.retrieved.length} chunks · ${result.retriever_mode || "hybrid"}` : "Hybrid BM25 + Dense",
      ms: totalMs && genMs !== undefined && verMs !== undefined ? Math.max(0, totalMs - genMs - verMs) : undefined,
      status: loading ? "active" : result ? "done" : "idle",
    },
    {
      code: "02",
      label: "Extract & Draft",
      sub: result ? `${result.draft_claims.length} draft claims` : "Structured JSON",
      ms: genMs,
      status: loading ? "active" : result ? "done" : "idle",
    },
    {
      code: "03",
      label: "Verify Claims",
      sub: result
        ? result.retry_count > 0
          ? `${result.retry_count} retry rewrite${result.retry_count > 1 ? "s" : ""}`
          : "Entailment check"
        : "gpt-oss-120b Judge",
      ms: verMs,
      status: loading
        ? "pending"
        : result
        ? result.retry_count > 0
          ? "warn"
          : "done"
        : "idle",
    },
    {
      code: "04",
      label: result?.abstained ? "Abstain" : "Grounded",
      sub: result
        ? result.abstained
          ? "Insufficient evidence"
          : `${result.citations.length} verified citations`
        : "Final output",
      ms: totalMs,
      status: loading
        ? "pending"
        : result
        ? result.abstained
          ? "abstain"
          : "done"
        : "idle",
    },
  ];

  return (
    <div className="grid grid-cols-2 lg:grid-cols-4 gap-2.5">
      {steps.map((s, idx) => {
        const isDone = s.status === "done";
        const isWarn = s.status === "warn";
        const isAbstain = s.status === "abstain";
        const isActive = s.status === "active";

        const borderColor = isAbstain
          ? "border-[#BE123C]/40 bg-[#FFF1F2]"
          : isWarn
          ? "border-[#B45309]/40 bg-[#FFFBEB]"
          : isDone
          ? "border-[#0F766E]/35 bg-[#FFFFFF]"
          : isActive
          ? "border-[#0F766E] bg-[#F0FDFA]"
          : "border-[#E4E4E7] bg-[#FFFFFF]";

        return (
          <motion.div
            key={s.code}
            initial={{ opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ ...TRANSITION, delay: idx * 0.03 }}
            className={`relative rounded-md border px-3 py-2.5 ${borderColor}`}
          >
            <div className="flex items-center justify-between">
              <span className="tabular-mono text-[11px] font-medium text-[#71717A]">
                {s.code}
              </span>
              {isActive && (
                <span className="inline-block w-2 h-2 rounded-full bg-[#0F766E] animate-pulse" />
              )}
              {isDone && <Check className="w-3.5 h-3.5 text-[#0F766E]" />}
              {isWarn && <AlertTriangle className="w-3.5 h-3.5 text-[#B45309]" />}
              {isAbstain && <XCircle className="w-3.5 h-3.5 text-[#BE123C]" />}
            </div>
            <div className="mt-1 flex items-baseline justify-between gap-2">
              <span className="text-[13px] font-semibold text-[#18181B]">{s.label}</span>
              {s.ms !== undefined && (
                <span className="tabular-mono text-[11px] text-[#52525B]">
                  {Math.round(s.ms)}ms
                </span>
              )}
            </div>
            <p className="mt-0.5 text-[11px] text-[#52525B] truncate">{s.sub}</p>
          </motion.div>
        );
      })}
    </div>
  );
};
