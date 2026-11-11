import React from 'react';
import { GitBranch, ExternalLink, Link2, CheckCircle2, ShieldAlert, BookOpen } from 'lucide-react';

export default function CitationNetwork({ citationExplanation, onSelectPrecedent }) {
  if (!citationExplanation) {
    return <p className="text-slate-400 text-xs italic">No citation relationships extracted.</p>;
  }

  const {
    total_citations_count = 0,
    resolved_intra_corpus_count = 0,
    external_precedents_count = 0,
    ambiguous_count = 0,
    resolved_precedents = [],
    external_authorities = [],
    inter_result_citations = [],
    doctrinal_caveat = '',
  } = citationExplanation;

  return (
    <div className="space-y-4">
      {/* 1. Citation Metrics Bar */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-center text-xs">
        <div className="p-2.5 rounded-lg bg-[#080E1E] border border-legal-border/70">
          <span className="text-[10px] uppercase font-mono text-slate-400 block">Total Citations</span>
          <span className="font-serif font-bold text-base text-white">{total_citations_count}</span>
        </div>
        <div className="p-2.5 rounded-lg bg-[#080E1E] border border-emerald-500/30">
          <span className="text-[10px] uppercase font-mono text-emerald-400 block">Corpus Precedents</span>
          <span className="font-serif font-bold text-base text-emerald-300">{resolved_intra_corpus_count}</span>
        </div>
        <div className="p-2.5 rounded-lg bg-[#080E1E] border border-blue-500/30">
          <span className="text-[10px] uppercase font-mono text-blue-400 block">External Precedents</span>
          <span className="font-serif font-bold text-base text-blue-300">{external_precedents_count}</span>
        </div>
        <div className="p-2.5 rounded-lg bg-[#080E1E] border border-slate-700">
          <span className="text-[10px] uppercase font-mono text-slate-400 block">Cross-Result Links</span>
          <span className="font-serif font-bold text-base text-amber-300">{inter_result_citations.length}</span>
        </div>
      </div>

      {/* 2. Cross-Result Links (If this judgment cites another retrieved case!) */}
      {inter_result_citations.length > 0 && (
        <div className="p-3.5 rounded-xl bg-amber-950/20 border border-legal-gold/40 space-y-2">
          <div className="flex items-center gap-2 text-xs font-semibold text-amber-300">
            <Link2 className="w-4 h-4 text-legal-gold" />
            <span>Inter-Result Citation Cross-Link</span>
          </div>
          <div className="space-y-1.5">
            {inter_result_citations.map((c, idx) => (
              <div
                key={idx}
                className="p-2.5 rounded-lg bg-[#070D1E] border border-amber-500/30 text-xs flex items-center justify-between"
              >
                <div>
                  <span className="font-bold text-white block">{c.target_case_name || c.target_document_key}</span>
                  <span className="text-[11px] text-slate-300 font-mono">
                    Citation: {c.normalized_citation}
                  </span>
                </div>
                <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-legal-gold/20 text-amber-300 border border-legal-gold/40">
                  CO-RETRIEVED
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* 3. Resolved Precedents in Corpus */}
      {resolved_precedents.length > 0 && (
        <div className="space-y-2">
          <h4 className="text-xs font-mono uppercase tracking-wider text-emerald-400 flex items-center gap-1.5">
            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
            <span>Resolved Supreme Court Corpus Precedents</span>
          </h4>
          <div className="space-y-1.5 max-h-48 overflow-y-auto pr-1">
            {resolved_precedents.map((p, idx) => (
              <div
                key={idx}
                className="p-2.5 rounded-lg bg-[#080E1E] border border-legal-border/60 hover:border-emerald-500/40 transition-colors text-xs flex items-center justify-between"
              >
                <div>
                  <span className="font-medium text-slate-200 block">
                    {p.target_case_name || p.target_document_key}
                  </span>
                  <span className="text-[11px] text-slate-400 font-mono">
                    {p.normalized_citation}
                  </span>
                </div>
                {p.target_document_key && onSelectPrecedent && (
                  <button
                    onClick={() => onSelectPrecedent(p.target_document_key)}
                    className="text-[11px] text-legal-gold hover:underline flex items-center gap-1 px-2 py-1 rounded bg-legal-navy"
                  >
                    <span>View Text</span>
                    <ExternalLink className="w-3 h-3" />
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* 4. External Authorities Referenced */}
      {external_authorities.length > 0 && (
        <div className="space-y-2">
          <h4 className="text-xs font-mono uppercase tracking-wider text-blue-400 flex items-center gap-1.5">
            <BookOpen className="w-3.5 h-3.5 text-blue-400" />
            <span>External Judicial Authorities Cited</span>
          </h4>
          <div className="flex flex-wrap gap-1.5">
            {external_authorities.slice(0, 10).map((auth, idx) => (
              <span
                key={idx}
                className="px-2.5 py-1 rounded-md text-[11px] font-mono bg-blue-950/30 text-blue-200 border border-blue-800/40"
              >
                {auth.normalized_text || auth.raw_text}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Doctrinal Warning */}
      <div className="p-2.5 rounded-lg bg-slate-900/40 border border-slate-800 text-[11px] text-slate-400 leading-relaxed">
        <strong>Doctrinal Notice: </strong>
        {doctrinal_caveat ||
          'Citations indicate judicial reference or precedent consideration. A citation reference does not independently establish legal relevance to the query without substantive ratio analysis.'}
      </div>
    </div>
  );
}

