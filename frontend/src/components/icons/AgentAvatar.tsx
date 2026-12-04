import React from "react";

export const AgentAvatar: React.FC<{ className?: string }> = ({ className = "w-7 h-7" }) => (
  <svg
    viewBox="0 0 32 32"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    className={className}
    aria-label="Oncology Research Agent"
  >
    <rect x="1" y="1" width="30" height="30" rx="6" fill="#F0FDFA" stroke="#0F766E" strokeWidth="1.25" />
    <path
      d="M10 8.5C14.5 11 17.5 13.5 22 16C17.5 18.5 14.5 21 10 23.5"
      stroke="#0F766E"
      strokeWidth="1.4"
      strokeLinecap="round"
    />
    <path
      d="M22 8.5C17.5 11 14.5 13.5 10 16C14.5 18.5 17.5 21 22 23.5"
      stroke="#0F766E"
      strokeWidth="1.4"
      strokeLinecap="round"
      strokeOpacity="0.55"
    />
    <line x1="11.5" y1="11.5" x2="20.5" y2="11.5" stroke="#0F766E" strokeWidth="1.1" strokeOpacity="0.45" />
    <line x1="11.5" y1="20.5" x2="20.5" y2="20.5" stroke="#0F766E" strokeWidth="1.1" strokeOpacity="0.45" />
    <circle cx="10" cy="8.5" r="1.6" fill="#0F766E" />
    <circle cx="22" cy="8.5" r="1.6" fill="#0F766E" />
    <circle cx="16" cy="16" r="1.8" fill="#0F766E" />
    <circle cx="10" cy="23.5" r="1.6" fill="#0F766E" />
    <circle cx="22" cy="23.5" r="1.6" fill="#0F766E" />
  </svg>
);

export const JudgeBadge: React.FC<{ passed?: boolean; className?: string }> = ({
  passed = true,
  className = "w-5 h-5",
}) => {
  const stroke = passed ? "#0F766E" : "#BE123C";
  const fill = passed ? "#F0FDFA" : "#FFF1F2";
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-label="Verification Judge Badge"
    >
      <path
        d="M12 2.5L19.5 5.5V11.2C19.5 16.1 16.3 20.1 12 21.5C7.7 20.1 4.5 16.1 4.5 11.2V5.5L12 2.5Z"
        fill={fill}
        stroke={stroke}
        strokeWidth="1.4"
      />
      {passed ? (
        <path
          d="M8.8 12.2L11 14.4L15.4 9.8"
          stroke={stroke}
          strokeWidth="1.6"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ) : (
        <path
          d="M9.5 9.5L14.5 14.5M14.5 9.5L9.5 14.5"
          stroke={stroke}
          strokeWidth="1.6"
          strokeLinecap="round"
        />
      )}
    </svg>
  );
};
