import React from "react";

export default function LawLingoLogo({ className = "w-9 h-9" }) {
  return (
    <svg
      viewBox="0 0 40 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-label="LawLingo Logo"
    >
      <rect width="40" height="40" rx="10" fill="#102A43" />
      <rect x="0.75" y="0.75" width="38.5" height="38.5" rx="9.25" stroke="#C59B27" strokeOpacity="0.55" strokeWidth="1.5" />
      {/* Scales Pillar & Beam */}
      <path d="M20 7.5V25" stroke="#D4AF37" strokeWidth="1.8" strokeLinecap="round" />
      <circle cx="20" cy="7" r="1.4" fill="#D4AF37" />
      <path d="M11 11.5C14 11.5 17 10.5 20 9.5C23 10.5 26 11.5 29 11.5" stroke="#D4AF37" strokeWidth="1.6" strokeLinecap="round" />
      {/* Left Scale Pan */}
      <path d="M11 11.5L8.2 18.2H13.8L11 11.5Z" stroke="#E8CE85" strokeWidth="1.2" strokeLinejoin="round" />
      <path d="M7.8 18.2C8.4 20.1 13.6 20.1 14.2 18.2" stroke="#D4AF37" strokeWidth="1.5" strokeLinecap="round" />
      {/* Right Scale Pan */}
      <path d="M29 11.5L26.2 18.2H31.8L29 11.5Z" stroke="#E8CE85" strokeWidth="1.2" strokeLinejoin="round" />
      <path d="M25.8 18.2C26.4 20.1 31.6 20.1 32.2 18.2" stroke="#D4AF37" strokeWidth="1.5" strokeLinecap="round" />
      {/* Open Law Book at Base */}
      <path
        d="M9.5 27.5C12.8 25.6 16.5 25.8 20 27.6C23.5 25.8 27.2 25.6 30.5 27.5V32.2C27.2 30.5 23.5 30.6 20 32.4C16.5 30.6 12.8 30.5 9.5 32.2V27.5Z"
        fill="#FAF6EE"
        fillOpacity="0.16"
        stroke="#FAF6EE"
        strokeWidth="1.4"
        strokeLinejoin="round"
      />
      <path d="M20 27.6V32.4" stroke="#D4AF37" strokeWidth="1.4" strokeLinecap="round" />
    </svg>
  );
}
