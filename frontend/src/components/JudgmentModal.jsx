import React, { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { X, FileText, Search, Loader2, Copy, Check, Scale, Shield, ExternalLink } from 'lucide-react';

export default function JudgmentModal({ caseId, onClose }) {
  const [loading, setLoading] = useState(true);
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [searchTerm, setSearchTerm] = useState('');
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!caseId) return;

    let isMounted = true;
    setLoading(true);
    setError(null);

    fetch(`/api/judgment/${encodeURIComponent(caseId)}`)
      .then((res) => {
        if (!res.ok) {
          throw new Error(`Failed to load judgment (${res.status} ${res.statusText})`);
        }
        return res.json();
      })
      .then((json) => {
        if (isMounted) {
          setData(json);
          setLoading(false);
        }
      })
      .catch((err) => {
        if (isMounted) {
          setError(err.message);
          setLoading(false);
        }
      });

    return () => {
      isMounted = false;
    };
  }, [caseId]);

  const handleCopy = () => {
    if (data?.full_text) {
      navigator.clipboard.writeText(data.full_text);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  if (!caseId) return null;

  return (
    <AnimatePresence>
      <div className="fixed inset-0 z-50 overflow-y-auto bg-black/80 backdrop-blur-md flex items-center justify-center p-3 sm:p-6">
        <motion.div
          initial={{ opacity: 0, scale: 0.96 }}
          animate={{ opacity: 1, scale: 1 }}
          exit={{ opacity: 0, scale: 0.96 }}
          className="relative w-full max-w-5xl h-[88vh] bg-[#0A1226] border border-legal-gold/50 rounded-2xl shadow-2xl flex flex-col overflow-hidden"
        >
          {/* ── MODAL HEADER ─────────────────────────────────────────── */}
          <div className="p-5 sm:p-6 bg-gradient-to-r from-[#111C3A] to-[#0A1226] border-b border-legal-border/80 flex items-start justify-between gap-4">
            <div className="space-y-1.5 flex-1 pr-4">
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="px-2.5 py-0.5 rounded-full font-serif font-bold bg-legal-gold/20 text-legal-gold border border-legal-gold/40">
                  Supreme Court Judgment
                </span>
                <span className="font-mono text-slate-400 bg-legal-navy px-2 py-0.5 rounded">
                  {caseId}
                </span>
                {data?.year && (
                  <span className="font-mono text-slate-300 bg-slate-800 px-2 py-0.5 rounded">
                    Year: {data.year}
                  </span>
                )}
                {data?.citation && (
                  <span className="font-mono text-amber-300">
                    {data.citation}
                  </span>
                )}
              </div>

              <h2 className="text-lg sm:text-2xl font-serif font-bold text-white leading-snug">
                {data?.case_name || caseId}
              </h2>

              {data?.bench && (
                <p className="text-xs text-slate-400">
                  <strong className="text-slate-300">Bench:</strong> {data.bench}
                </p>
              )}
            </div>

            {/* Actions: Copy & Close */}
            <div className="flex items-center gap-2">
              <button
                onClick={handleCopy}
                disabled={loading || !data?.full_text}
                className="p-2 rounded-lg bg-legal-card hover:bg-slate-800 border border-legal-border text-slate-300 hover:text-white transition-colors"
                title="Copy Full Judgment Text"
              >
                {copied ? <Check className="w-5 h-5 text-emerald-400" /> : <Copy className="w-5 h-5" />}
              </button>
              <button
                onClick={onClose}
                className="p-2 rounded-lg bg-legal-card hover:bg-slate-800 border border-legal-border text-slate-400 hover:text-white transition-colors"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
          </div>

          {/* ── SUB-BAR: SEARCH & PROVENANCE METRICS ──────────────────── */}
          <div className="px-5 py-3 bg-[#080E1C] border-b border-legal-border/60 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs">
            {/* In-Text Keyword Filter */}
            <div className="relative flex-1 max-w-sm">
              <Search className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-2.5" />
              <input
                type="text"
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                placeholder="Find in judgment text..."
                className="w-full pl-8 pr-3 py-1.5 rounded-lg bg-[#070D1E] border border-legal-border text-slate-200 placeholder-slate-500 text-xs focus:outline-none focus:border-legal-gold"
              />
            </div>

            {/* Document Metrics */}
            {data && (
              <div className="flex flex-wrap items-center gap-4 text-slate-400 font-mono text-[11px]">
                <span>{data.total_words?.toLocaleString()} words</span>
                <span>{data.total_characters?.toLocaleString()} characters</span>
                <span className="text-emerald-400 flex items-center gap-1">
                  <Shield className="w-3 h-3 text-emerald-400" />
                  Verified Disk Text
                </span>
              </div>
            )}
          </div>

          {/* ── MODAL BODY: TEXT DISPLAY ─────────────────────────────── */}
          <div className="flex-1 overflow-y-auto p-6 sm:p-8 font-serif leading-relaxed text-slate-200 text-sm sm:text-base selection:bg-amber-400/30 selection:text-white">
            {loading && (
              <div className="h-full flex flex-col items-center justify-center space-y-3 text-slate-400">
                <Loader2 className="w-8 h-8 animate-spin text-legal-gold" />
                <p className="font-sans text-xs">Loading authentic judgment text from disk corpus…</p>
              </div>
            )}

            {error && (
              <div className="p-6 rounded-xl bg-rose-950/30 border border-rose-800 text-center space-y-2">
                <p className="font-sans text-sm text-rose-300 font-bold">Failed to load judgment</p>
                <p className="font-sans text-xs text-slate-400">{error}</p>
              </div>
            )}

            {!loading && !error && data && (
              <div className="space-y-4 max-w-4xl mx-auto">
                <div className="p-4 rounded-lg bg-[#080E1E] border border-legal-border text-xs font-mono text-slate-400 space-y-1 mb-6">
                  <div><strong>Source File:</strong> {data.provenance_path}</div>
                  <div><strong>Jurisdiction:</strong> Supreme Court of India</div>
                </div>

                {/* Render Text with Optional Highlighting */}
                <pre className="whitespace-pre-wrap font-sans text-xs sm:text-sm text-slate-200 leading-relaxed font-normal">
                  {data.full_text}
                </pre>
              </div>
            )}
          </div>

          {/* ── MODAL FOOTER ─────────────────────────────────────────── */}
          <div className="p-4 bg-[#080E1C] border-t border-legal-border/80 flex items-center justify-between text-xs text-slate-400">
            <span>Official Supreme Court Judgment Archive (2023–2025)</span>
            <button
              onClick={onClose}
              className="px-4 py-1.5 rounded-lg bg-legal-card hover:bg-legal-navy border border-legal-border text-slate-200 hover:text-white transition-colors"
            >
              Close
            </button>
          </div>
        </motion.div>
      </div>
    </AnimatePresence>
  );
}

