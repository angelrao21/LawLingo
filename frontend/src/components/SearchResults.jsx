import React from 'react';
import { motion } from 'framer-motion';
import { Scale, Clock, Layers, GitBranch, Hash, Book, CheckCircle, AlertTriangle, FileText } from 'lucide-react';
import JudgmentCard from './JudgmentCard';

export default function SearchResults({
  searchResponse,
  onViewFullText,
}) {
  if (!searchResponse) {
    return null;
  }

  const {
    query,
    total_retrieved = 0,
    mode = 'document',
    execution_profile_ms = {},
    query_analysis = {},
    results = [],
    inter_case_graph = {},
  } = searchResponse;

  const totalTimeMs = execution_profile_ms.api_total_ms || execution_profile_ms.total_ms || 0;
  const retrievalMs = execution_profile_ms.retrieval_ms || 0;
  const explanationMs = execution_profile_ms.explanation_ms || 0;

  const detectedSections = query_analysis.identified_sections || [];
  const detectedStatutes = query_analysis.identified_statutes || [];
  const interEdges = inter_case_graph.edges || [];

  return (
    <section id="search-results-section" className="py-12 bg-[#050A16] border-t border-legal-border/40">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 space-y-8">
        
        {/* ── TOP SUMMARY BAR ────────────────────────────────────────── */}
        <div className="p-6 rounded-2xl bg-gradient-to-r from-[#111C3A] via-[#0D1630] to-[#080E20] border border-legal-gold/40 shadow-gold-glow">
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
            
            {/* Left: Query & Retrieval Mode */}
            <div className="space-y-1">
              <div className="flex items-center gap-2">
                <span className="px-2.5 py-0.5 rounded-full text-xs font-mono font-bold bg-legal-gold/20 text-legal-gold border border-legal-gold/40">
                  HYBRID RETRIEVAL (BM25 + SEMANTIC RRF)
                </span>
                <span className="text-xs text-slate-400 font-mono">
                  Mode: {mode.toUpperCase()}
                </span>
              </div>

              <h2 className="text-xl sm:text-2xl font-serif font-bold text-white leading-snug">
                Search Results for: <span className="text-amber-300">"{query}"</span>
              </h2>

              <p className="text-xs text-slate-300">
                Found <strong className="text-emerald-400 font-mono text-sm">{total_retrieved}</strong> relevant Indian Supreme Court judgments matching your query.
              </p>
            </div>

            {/* Right: Execution Timings */}
            <div className="flex flex-wrap items-center gap-3 text-xs font-mono">
              <div className="px-3 py-2 rounded-xl bg-[#080E1E] border border-legal-border text-center">
                <span className="text-[10px] text-slate-400 block uppercase">Total Latency</span>
                <span className="font-bold text-emerald-400 text-sm">
                  {(totalTimeMs / 1000).toFixed(2)}s
                </span>
              </div>

              <div className="px-3 py-2 rounded-xl bg-[#080E1E] border border-legal-border text-center">
                <span className="text-[10px] text-slate-400 block uppercase">Retrieval (RRF)</span>
                <span className="text-amber-300 text-xs font-semibold">
                  {retrievalMs.toFixed(0)} ms
                </span>
              </div>

              <div className="px-3 py-2 rounded-xl bg-[#080E1E] border border-legal-border text-center">
                <span className="text-[10px] text-slate-400 block uppercase">Neural Extraction</span>
                <span className="text-blue-300 text-xs font-semibold">
                  {explanationMs.toFixed(0)} ms
                </span>
              </div>
            </div>

          </div>

          {/* Query Analysis Tags */}
          {(detectedSections.length > 0 || detectedStatutes.length > 0) && (
            <div className="mt-4 pt-3 border-t border-legal-border/50 flex flex-wrap items-center gap-2 text-xs">
              <span className="font-mono text-slate-400 flex items-center gap-1">
                <Hash className="w-3.5 h-3.5 text-legal-gold" />
                Query Entities Detected:
              </span>
              {detectedSections.map((sec, i) => (
                <span
                  key={i}
                  className="px-2 py-0.5 rounded bg-blue-500/20 text-blue-300 border border-blue-500/40 font-mono text-xs"
                >
                  {sec}
                </span>
              ))}
              {detectedStatutes.map((stat, i) => (
                <span
                  key={i}
                  className="px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/40 font-sans text-xs"
                >
                  {stat}
                </span>
              ))}
            </div>
          )}
        </div>

        {/* ── INTER-CASE CITATION NETWORK BANNER ──────────────────────── */}
        {interEdges.length > 0 && (
          <div className="p-4 rounded-xl bg-gradient-to-r from-emerald-950/30 to-[#0A1628] border border-emerald-500/40 flex items-center justify-between text-xs">
            <div className="flex items-center gap-3">
              <div className="p-2 rounded-lg bg-emerald-500/20 text-emerald-300">
                <GitBranch className="w-4 h-4 text-emerald-400" />
              </div>
              <div>
                <span className="font-bold text-white block">
                  Connected Precedent Relationship Discovered
                </span>
                <span className="text-slate-300">
                  {interEdges.length} direct citation link(s) connect these top-retrieved judgments in the Supreme Court corpus.
                </span>
              </div>
            </div>
            <div className="hidden sm:flex items-center gap-2 font-mono text-[11px] text-emerald-300">
              {interEdges.map((e, idx) => (
                <span key={idx} className="px-2 py-1 rounded bg-[#070D1E] border border-emerald-500/40">
                  {e.source} ─CITES→ {e.target}
                </span>
              ))}
            </div>
          </div>
        )}

        {/* ── JUDGMENT RESULTS LIST ───────────────────────────────────── */}
        {results.length === 0 ? (
          <div className="p-12 text-center rounded-2xl bg-legal-card border border-legal-border/60 space-y-3">
            <AlertTriangle className="w-10 h-10 text-amber-400 mx-auto" />
            <h3 className="font-serif text-xl font-bold text-white">No Judgments Found</h3>
            <p className="text-slate-400 text-sm max-w-md mx-auto">
              Sorry, no particular judgment in the 2023–2025 Supreme Court corpus matches your search criteria. Try using broader legal terms or different statutory keywords.
            </p>
          </div>
        ) : (
          <div className="space-y-6">
            <div className="flex items-center justify-between text-xs font-mono text-slate-400">
              <span>RANKED AUTHORITIES ({results.length} RETURNED):</span>
              <span>CLICK TO EXPAND DETAILED EXPLAINABILITY &amp; EVIDENCE</span>
            </div>

            {results.map((res, idx) => (
              <JudgmentCard
                key={res.document_key || idx}
                result={res}
                index={idx}
                onViewFullText={onViewFullText}
              />
            ))}
          </div>
        )}

      </div>
    </section>
  );
}

