import React from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ExternalLink, X } from "lucide-react";
import type { CitationItem, RetrievedChunk } from "../types";
import { SourceBadge } from "./icons/SourceBadges";
import { JudgeBadge } from "./icons/AgentAvatar";

interface EvidenceDrawerProps {
  citation: CitationItem | null;
  citationIndex: number | null;
  chunk: RetrievedChunk | undefined;
  onClose: () => void;
}

const DRAWER_TRANSITION = { type: "spring" as const, stiffness: 400, damping: 32 };

function renderHighlightedChunk(fullText: string, quote: string) {
  if (!quote) return <span>{fullText}</span>;
  const idx = fullText.toLowerCase().indexOf(quote.toLowerCase());
  if (idx === -1) return <span>{fullText}</span>;
  const before = fullText.slice(0, idx);
  const match = fullText.slice(idx, idx + quote.length);
  const after = fullText.slice(idx + quote.length);
  return (
    <>
      <span>{before}</span>
      <mark className="bg-[#CCFBF1] text-[#0F766E] font-medium px-0.5 rounded-sm">
        {match}
      </mark>
      <span>{after}</span>
    </>
  );
}

export const EvidenceDrawer: React.FC<EvidenceDrawerProps> = ({
  citation,
  citationIndex,
  chunk,
  onClose,
}) => {
  const fullText = chunk?.chunk_text || chunk?.text || "";
  const title = citation?.source_title || chunk?.title || chunk?.source_title || citation?.doc_id;
  const pubDate = citation?.publication_date || chunk?.pub_date || "n/a";
  const url = citation?.url || chunk?.url;
  const section = citation?.section_heading || chunk?.section_heading || "Body";

  return (
    <AnimatePresence>
      {citation && (
        <motion.aside
          key="evidence-drawer"
          initial={{ x: 380, opacity: 0 }}
          animate={{ x: 0, opacity: 1 }}
          exit={{ x: 380, opacity: 0 }}
          transition={DRAWER_TRANSITION}
          className="fixed top-12 right-0 bottom-0 w-full sm:w-[380px] bg-[#FFFFFF] border-l border-[#E4E4E7] z-30 flex flex-col"
        >
          <div className="px-4 py-3 border-b border-[#E4E4E7] flex items-center justify-between">
            <div className="flex items-center gap-2">
              <span className="tabular-mono text-xs font-semibold px-1.5 py-0.5 rounded bg-[#F0FDFA] text-[#0F766E] border border-[#99F6E4]">
                [{citationIndex}]
              </span>
              <span className="text-xs font-semibold uppercase tracking-wider text-[#52525B]">
                Evidence Inspector
              </span>
            </div>
            <button
              onClick={onClose}
              className="p-1 rounded hover:bg-[#F4F4F5] text-[#52525B] transition-colors"
              aria-label="Close evidence drawer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <div className="flex-1 overflow-y-auto p-4 space-y-4">
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <SourceBadge source={chunk?.source} docId={citation.doc_id} />
                <span className="tabular-mono text-[11px] text-[#71717A]">{pubDate}</span>
              </div>
              <h3 className="text-sm font-semibold text-[#18181B] leading-snug">{title}</h3>
              <div className="flex flex-wrap items-center gap-2 text-[11px] text-[#52525B]">
                <span className="tabular-mono bg-[#FAFAF9] border border-[#E4E4E7] px-1.5 py-0.5 rounded">
                  {citation.chunk_id}
                </span>
                <span>{section}</span>
              </div>
              {url && (
                <a
                  href={url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-xs font-medium text-[#0F766E] hover:underline"
                >
                  <span>View primary source</span>
                  <ExternalLink className="w-3 h-3" />
                </a>
              )}
            </div>

            <div className="border-t border-[#E4E4E7] pt-3 space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-[#71717A]">
                  Synthesized Claim
                </span>
                <span className="inline-flex items-center gap-1 text-[11px] font-medium text-[#0F766E]">
                  <JudgeBadge passed={citation.resolved} className="w-4 h-4" />
                  <span>{citation.resolved ? "Verbatim Span" : "Paraphrased Span"}</span>
                </span>
              </div>
              <p className="font-serif text-[15px] leading-relaxed text-[#18181B]">
                {citation.sentence}
              </p>
            </div>

            <div className="border-t border-[#E4E4E7] pt-3 space-y-1.5">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[#71717A]">
                Verbatim Quote
              </span>
              <blockquote className="text-xs leading-relaxed text-[#18181B] border-l-2 border-[#0F766E] pl-3 py-0.5 bg-[#F0FDFA]/50">
                "{citation.quote}"
              </blockquote>
            </div>

            <div className="border-t border-[#E4E4E7] pt-3 space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-[#71717A]">
                  Full Chunk Passage
                </span>
                <span className="tabular-mono text-[11px] text-[#71717A]">
                  chars {citation.char_start}–{citation.char_end}
                </span>
              </div>
              <p className="text-xs leading-relaxed text-[#3F3F46] bg-[#FAFAF9] border border-[#E4E4E7] rounded p-3">
                {renderHighlightedChunk(fullText, citation.quote)}
              </p>
            </div>
          </div>
        </motion.aside>
      )}
    </AnimatePresence>
  );
};
