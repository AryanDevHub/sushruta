import React from "react";

export const SourceBadge: React.FC<{ source?: string; docId?: string }> = ({ source, docId }) => {
  const isPdq = source === "nci_pdq" || (docId || "").startsWith("NCI-PDQ");
  return (
    <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded border border-[#E4E4E7] bg-[#FAFAF9] text-[11px] font-medium text-[#18181B]">
      {isPdq ? (
        <svg viewBox="0 0 16 16" className="w-3.5 h-3.5" fill="none" aria-hidden="true">
          <rect x="1.5" y="1.5" width="13" height="13" rx="2.5" stroke="#0F766E" strokeWidth="1.2" />
          <path d="M5 11V5H8C9.2 5 10 5.7 10 6.8C10 7.9 9.2 8.6 8 8.6H5" stroke="#0F766E" strokeWidth="1.3" strokeLinecap="round" />
        </svg>
      ) : (
        <svg viewBox="0 0 16 16" className="w-3.5 h-3.5" fill="none" aria-hidden="true">
          <circle cx="8" cy="8" r="6.2" stroke="#0F766E" strokeWidth="1.2" />
          <path d="M5.2 8H10.8M8 5.2V10.8" stroke="#0F766E" strokeWidth="1.3" strokeLinecap="round" />
        </svg>
      )}
      <span>{isPdq ? "NCI PDQ" : "PubMed Central"}</span>
    </span>
  );
};
