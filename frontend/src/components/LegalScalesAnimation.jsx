import React from 'react';
import { motion } from 'framer-motion';

export default function LegalScalesAnimation() {
  return (
    <div className="relative w-full max-w-md mx-auto aspect-square flex items-center justify-center select-none pointer-events-none">
      {/* Background glow circle */}
      <div className="absolute inset-0 bg-gradient-to-tr from-amber-500/10 via-blue-500/10 to-transparent rounded-full blur-3xl animate-pulse" />

      {/* Subtle courthouse column outlines in background */}
      <div className="absolute inset-x-8 bottom-4 flex justify-between opacity-15">
        {[...Array(6)].map((_, i) => (
          <div key={i} className="w-4 h-56 bg-gradient-to-t from-legal-gold to-transparent rounded-t" />
        ))}
      </div>

      <svg
        viewBox="0 0 400 400"
        className="w-full h-full drop-shadow-[0_10px_25px_rgba(212,175,55,0.25)]"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
      >
        <defs>
          <linearGradient id="goldGrad" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#FFF0BA" />
            <stop offset="50%" stopColor="#D4AF37" />
            <stop offset="100%" stopColor="#8A6710" />
          </linearGradient>
          <linearGradient id="pillarGrad" x1="0%" y1="0%" x2="0%" y2="100%">
            <stop offset="0%" stopColor="#D4AF37" />
            <stop offset="100%" stopColor="#0B132B" />
          </linearGradient>
          <filter id="glow" x="-20%" y="-20%" width="140%" height="140%">
            <feGaussianBlur stdDeviation="6" result="blur" />
            <feComposite in="SourceGraphic" in2="blur" operator="over" />
          </filter>
        </defs>

        {/* Central Stand / Pedestal */}
        <path d="M160 360 L240 360 L225 340 L175 340 Z" fill="url(#goldGrad)" />
        <rect x="185" y="320" width="30" height="20" rx="3" fill="url(#goldGrad)" />
        <rect x="195" y="100" width="10" height="220" rx="2" fill="url(#goldGrad)" opacity="0.9" />

        {/* Pillar Capital & Finial */}
        <circle cx="200" cy="95" r="14" fill="url(#goldGrad)" filter="url(#glow)" />
        <circle cx="200" cy="95" r="6" fill="#070D1E" />
        <polygon points="200,68 205,82 195,82" fill="url(#goldGrad)" />

        {/* Animated Tilting Beam */}
        <motion.g
          animate={{ rotate: [-4, 4, -4] }}
          transition={{ duration: 6, repeat: Infinity, ease: "easeInOut" }}
          style={{ originX: "200px", originY: "95px" }}
        >
          {/* Main Balance Beam */}
          <path
            d="M60 95 Q 200 88 340 95"
            stroke="url(#goldGrad)"
            strokeWidth="5"
            strokeLinecap="round"
          />

          {/* Left Pan Chains & Pan */}
          <g>
            <circle cx="65" cy="95" r="4" fill="url(#goldGrad)" />
            <line x1="65" y1="95" x2="35" y2="185" stroke="#D4AF37" strokeWidth="1.5" opacity="0.75" />
            <line x1="65" y1="95" x2="95" y2="185" stroke="#D4AF37" strokeWidth="1.5" opacity="0.75" />
            {/* Left Pan */}
            <path
              d="M25 185 Q 65 215 105 185 Z"
              fill="url(#goldGrad)"
              opacity="0.85"
            />
            {/* Document icon inside Left Pan */}
            <rect x="55" y="160" width="20" height="25" rx="2" fill="#F8F9FA" opacity="0.9" />
            <line x1="59" y1="168" x2="71" y2="168" stroke="#0B132B" strokeWidth="1.5" />
            <line x1="59" y1="173" x2="69" y2="173" stroke="#0B132B" strokeWidth="1.5" />
          </g>

          {/* Right Pan Chains & Pan */}
          <g>
            <circle cx="335" cy="95" r="4" fill="url(#goldGrad)" />
            <line x1="335" y1="95" x2="305" y2="185" stroke="#D4AF37" strokeWidth="1.5" opacity="0.75" />
            <line x1="335" y1="95" x2="365" y2="185" stroke="#D4AF37" strokeWidth="1.5" opacity="0.75" />
            {/* Right Pan */}
            <path
              d="M295 185 Q 335 215 375 185 Z"
              fill="url(#goldGrad)"
              opacity="0.85"
            />
            {/* Precedent Book icon inside Right Pan */}
            <rect x="325" y="162" width="20" height="23" rx="2" fill="#D4AF37" opacity="0.95" />
            <line x1="329" y1="169" x2="341" y2="169" stroke="#070D1E" strokeWidth="1.5" />
            <line x1="329" y1="174" x2="339" y2="174" stroke="#070D1E" strokeWidth="1.5" />
          </g>
        </motion.g>

        {/* Orbiting particles representing citations */}
        <motion.circle
          cx="200"
          cy="200"
          r="140"
          stroke="#D4AF37"
          strokeWidth="0.8"
          strokeDasharray="4 8"
          opacity="0.25"
          animate={{ rotate: 360 }}
          transition={{ duration: 30, repeat: Infinity, ease: "linear" }}
          style={{ originX: "200px", originY: "200px" }}
        />
      </svg>
    </div>
  );
}

