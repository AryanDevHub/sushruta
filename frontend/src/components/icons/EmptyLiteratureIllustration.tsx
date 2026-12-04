import React from "react";

export const EmptyLiteratureIllustration: React.FC<{ className?: string }> = ({
  className = "w-56 h-40",
}) => (
  <svg
    viewBox="0 0 240 160"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    className={className}
    aria-hidden="true"
  >
    {/* Back journal page */}
    <rect x="44" y="22" width="112" height="118" rx="4" fill="#FFFFFF" stroke="#E4E4E7" strokeWidth="1.2" />
    <line x1="60" y1="42" x2="112" y2="42" stroke="#E4E4E7" strokeWidth="2" strokeLinecap="round" />
    <line x1="60" y1="54" x2="136" y2="54" stroke="#F4F4F5" strokeWidth="2" strokeLinecap="round" />
    <line x1="60" y1="64" x2="128" y2="64" stroke="#F4F4F5" strokeWidth="2" strokeLinecap="round" />

    {/* Front journal page */}
    <rect x="82" y="34" width="114" height="106" rx="4" fill="#FFFFFF" stroke="#D4D4D8" strokeWidth="1.2" />
    <line x1="98" y1="54" x2="146" y2="54" stroke="#0F766E" strokeWidth="2" strokeLinecap="round" />
    <line x1="98" y1="68" x2="178" y2="68" stroke="#E4E4E7" strokeWidth="2" strokeLinecap="round" />
    <line x1="98" y1="78" x2="170" y2="78" stroke="#E4E4E7" strokeWidth="2" strokeLinecap="round" />
    <line x1="98" y1="88" x2="162" y2="88" stroke="#E4E4E7" strokeWidth="2" strokeLinecap="round" />
    <rect x="98" y="102" width="38" height="16" rx="3" fill="#F0FDFA" stroke="#99F6E4" strokeWidth="1" />
    <line x1="105" y1="110" x2="129" y2="110" stroke="#0F766E" strokeWidth="1.5" strokeLinecap="round" />

    {/* Citation graph overlay */}
    <path
      d="M32 108C48 92 64 96 82 76C94 62 110 64 128 48"
      stroke="#0F766E"
      strokeWidth="1.3"
      strokeDasharray="3 3"
    />
    <circle cx="32" cy="108" r="3.5" fill="#FFFFFF" stroke="#0F766E" strokeWidth="1.4" />
    <circle cx="82" cy="76" r="3.5" fill="#F0FDFA" stroke="#0F766E" strokeWidth="1.4" />
    <circle cx="128" cy="48" r="3.5" fill="#0F766E" />
  </svg>
);
