import React, { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { BookOpen, Code2, Scale } from "lucide-react";
import { usePreferences } from "../context/PreferencesContext";

export function PageTransition({ children, pageKey }) {
  return (
    <motion.div
      key={pageKey}
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.24, ease: "easeOut" }}
      className="space-y-6"
    >
      {children}
    </motion.div>
  );
}

export function StaggerItem({ children, delay = 0, className = "" }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28, delay, ease: "easeOut" }}
      className={className}
    >
      {children}
    </motion.div>
  );
}

export function AnimatedNumber({ value, suffix = "", decimals = 0 }) {
  const [display, setDisplay] = useState(value);
  useEffect(() => {
    const target = Number(value);
    if (!Number.isFinite(target)) {
      setDisplay(value);
      return;
    }
    const duration = 500;
    const start = performance.now();
    let raf;
    const step = (now) => {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      const current = target * eased;
      setDisplay(
        decimals > 0 ? current.toFixed(decimals) : Math.round(current).toLocaleString()
      );
      if (t < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [value, decimals]);

  return (
    <span>
      {display}
      {suffix}
    </span>
  );
}

export function ModeExplainer({ simpleText, technicalText, titleSimple, titleTechnical }) {
  const { isSimple } = usePreferences();
  return (
    <div
      className={`rounded-xl border px-4 py-3 text-sm leading-relaxed transition-colors ${
        isSimple
          ? "bg-brass-50/70 border-brass-200 text-navy-900"
          : "bg-navy-50/80 border-navy-200 text-navy-800"
      }`}
    >
      <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider mb-1">
        {isSimple ? (
          <>
            <BookOpen className="w-3.5 h-3.5 text-brass-600" />
            <span className="text-brass-700">{titleSimple || "Plain-Language Guide"}</span>
          </>
        ) : (
          <>
            <Code2 className="w-3.5 h-3.5 text-navy-700" />
            <span className="text-navy-700">{titleTechnical || "Technical Specification"}</span>
          </>
        )}
      </div>
      <p className="text-xs sm:text-sm text-navy-800">{isSimple ? simpleText : technicalText}</p>
    </div>
  );
}

export function LegalLoadingState({ message }) {
  return (
    <div className="legal-card p-8 flex flex-col items-center justify-center text-center space-y-3">
      <motion.div
        animate={{ rotate: [-6, 6, -6] }}
        transition={{ repeat: Infinity, duration: 1.8, ease: "easeInOut" }}
        className="w-12 h-12 rounded-full bg-navy-900 border border-brass-400/60 flex items-center justify-center shadow-sm"
      >
        <Scale className="w-6 h-6 text-brass-400" />
      </motion.div>
      <p className="text-sm font-medium text-navy-800">{message}</p>
      <div className="w-40 h-1.5 bg-ivory-200 rounded-full overflow-hidden">
        <motion.div
          animate={{ x: ["-100%", "100%"] }}
          transition={{ repeat: Infinity, duration: 1.2, ease: "linear" }}
          className="h-full w-1/2 bg-gradient-to-r from-navy-700 via-brass-500 to-teal-600 rounded-full"
        />
      </div>
    </div>
  );
}
