import React from "react";
import { motion } from "framer-motion";

export default function LadyJusticeArt({ className = "w-full max-w-md mx-auto" }) {
  return (
    <div className={`relative ${className}`}>
      <svg
        viewBox="0 0 360 360"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        className="w-full h-auto drop-shadow-[0_18px_40px_rgba(17,21,16,0.35)]"
        aria-label="Lady Justice and Scales Architectural Illustration"
      >
        {/* Architectural Arch & Halo */}
        <circle cx="180" cy="180" r="158" fill="#111510" stroke="#C9B58A" strokeOpacity="0.45" strokeWidth="1.2" />
        <circle cx="180" cy="180" r="142" stroke="#C9B58A" strokeOpacity="0.2" strokeDasharray="3 5" strokeWidth="1" />
        <path
          d="M90 295V155C90 105 130 65 180 65C230 65 270 105 270 155V295"
          stroke="#C9B58A"
          strokeOpacity="0.28"
          strokeWidth="1.2"
        />

        {/* Pedestal */}
        <rect x="96" y="294" width="168" height="12" rx="2" fill="#20251E" stroke="#C9B58A" strokeOpacity="0.55" strokeWidth="1.2" />
        <rect x="114" y="280" width="132" height="14" rx="2" fill="#1A1F18" stroke="#C9B58A" strokeOpacity="0.4" strokeWidth="1" />

        {/* Central Pillar */}
        <line x1="180" y1="82" x2="180" y2="280" stroke="#C9B58A" strokeWidth="2.2" />
        <circle cx="180" cy="78" r="5" fill="#C9B58A" />

        {/* Animated Balance Beam & Pans */}
        <motion.g
          animate={{ rotate: [-1.8, 1.8, -1.8] }}
          transition={{ repeat: Infinity, duration: 5.5, ease: "easeInOut" }}
          style={{ transformOrigin: "180px 104px" }}
        >
          <path d="M96 112C126 112 152 106 180 100C208 106 234 112 264 112" stroke="#C9B58A" strokeWidth="2.2" strokeLinecap="round" />
          {/* Left Pan */}
          <line x1="96" y1="112" x2="76" y2="176" stroke="#DFCFA8" strokeOpacity="0.7" strokeWidth="1.2" />
          <line x1="96" y1="112" x2="116" y2="176" stroke="#DFCFA8" strokeOpacity="0.7" strokeWidth="1.2" />
          <path d="M72 176C78 192 114 192 120 176H72Z" fill="#C9B58A" fillOpacity="0.22" stroke="#C9B58A" strokeWidth="1.6" />
          {/* Right Pan */}
          <line x1="264" y1="112" x2="244" y2="176" stroke="#DFCFA8" strokeOpacity="0.7" strokeWidth="1.2" />
          <line x1="264" y1="112" x2="284" y2="176" stroke="#DFCFA8" strokeOpacity="0.7" strokeWidth="1.2" />
          <path d="M240 176C246 192 282 192 288 176H240Z" fill="#C9B58A" fillOpacity="0.22" stroke="#C9B58A" strokeWidth="1.6" />
        </motion.g>

        {/* Open Law Codex at Center */}
        <path
          d="M124 226C144 214 164 216 180 227C196 216 216 214 236 226V268C216 257 196 258 180 269C164 258 144 257 124 268V226Z"
          fill="#F2EDE1"
          fillOpacity="0.12"
          stroke="#F2EDE1"
          strokeWidth="1.6"
          strokeLinejoin="round"
        />
        <line x1="180" y1="227" x2="180" y2="269" stroke="#C9B58A" strokeWidth="1.6" />
        <line x1="136" y1="238" x2="168" y2="241" stroke="#C9B58A" strokeOpacity="0.55" strokeWidth="1.1" />
        <line x1="136" y1="248" x2="168" y2="251" stroke="#C9B58A" strokeOpacity="0.55" strokeWidth="1.1" />
        <line x1="192" y1="241" x2="224" y2="238" stroke="#C9B58A" strokeOpacity="0.55" strokeWidth="1.1" />
        <line x1="192" y1="251" x2="224" y2="248" stroke="#C9B58A" strokeOpacity="0.55" strokeWidth="1.1" />
      </svg>
    </div>
  );
}
