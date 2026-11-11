import React, { useState } from 'react';
import { Layers, CheckCircle, Info, FileText } from 'lucide-react';

export default function RhetoricalTabs({ rhetoricalEvidence }) {
  if (!rhetoricalEvidence) {
    return <p className="text-slate-400 text-xs italic">No discourse data available.</p>;
  }

  const {
    role_counts = {},
    role_percentages = {},
    salient_paragraphs_by_role = {},
    ratio_decidendi_evidence = null,
    operative_decision_evidence = null,
  } = rhetoricalEvidence;

  const roles = [
    { id: 'REASONING', label: 'Reasoning', color: 'text-amber-300 border-amber-500/40 bg-amber-500/10' },
    { id: 'DECISION', label: 'Decision', color: 'text-emerald-300 border-emerald-500/40 bg-emerald-500/10' },
    { id: 'ARGUMENTS', label: 'Arguments', color: 'text-blue-300 border-blue-500/40 bg-blue-500/10' },
    { id: 'FACTS', label: 'Facts', color: 'text-purple-300 border-purple-500/40 bg-purple-500/10' },
    { id: 'ISSUES', label: 'Issues', color: 'text-rose-300 border-rose-500/40 bg-rose-500/10' },
    { id: 'EVIDENCE', label: 'Evidence', color: 'text-teal-300 border-teal-500/40 bg-teal-500/10' },
    { id: 'PROCEDURAL', label: 'Procedural', color: 'text-slate-300 border-slate-600 bg-slate-800/40' },
  ];

  // Determine initial active tab based on available paragraphs
  const initialRole = roles.find((r) => (role_counts[r.id] || 0) > 0)?.id || 'ARGUMENTS';
  const [activeRole, setActiveRole] = useState(initialRole);

  const activeParagraphs = salient_paragraphs_by_role[activeRole] || [];

  return (
    <div className="space-y-4">
      {/* 1. Ratio Decidendi Highlight Card (If identified) */}
      {ratio_decidendi_evidence && (
        <div className="p-4 rounded-xl bg-gradient-to-r from-amber-950/30 via-[#101B36] to-legal-card border border-legal-gold/40 shadow-sm">
          <div className="flex items-center justify-between mb-2">
            <div className="flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-legal-gold" />
              <h4 className="text-xs font-serif font-bold text-amber-200 tracking-wide uppercase">
                Substantive Ratio Decidendi Evidence
              </h4>
            </div>
            <span className="text-[11px] font-mono text-legal-gold px-2 py-0.5 rounded bg-legal-gold/15">
              Role: {ratio_decidendi_evidence.primary_role} (conf: {(ratio_decidendi_evidence.confidence * 100).toFixed(1)}%)
            </span>
          </div>
          <p className="text-xs sm:text-sm text-slate-200 leading-relaxed italic bg-[#070D1E]/60 p-3 rounded-lg border border-legal-border/50">
            "{ratio_decidendi_evidence.text}"
          </p>
          <div className="flex items-center justify-between text-[11px] text-slate-400 mt-2 font-mono">
            <span>Paragraph #{ratio_decidendi_evidence.paragraph_index}</span>
            <span>Offsets: [{ratio_decidendi_evidence.char_start} : {ratio_decidendi_evidence.char_end}]</span>
          </div>
        </div>
      )}

      {/* 2. Canonical Role Selector Tabs */}
      <div>
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-mono uppercase tracking-wider text-slate-400">
            Discourse Role Distribution (InLegalBERT Sequence Classification):
          </span>
        </div>

        <div className="flex flex-wrap gap-1.5 pb-2 border-b border-legal-border/60">
          {roles.map((role) => {
            const count = role_counts[role.id] || 0;
            const pct = role_percentages[role.id] || 0;
            const isSelected = activeRole === role.id;

            return (
              <button
                key={role.id}
                onClick={() => setActiveRole(role.id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all flex items-center gap-2 border ${
                  isSelected
                    ? 'border-legal-gold bg-legal-gold/15 text-white shadow-sm'
                    : count > 0
                    ? 'border-legal-border/80 bg-legal-navy/50 text-slate-300 hover:bg-legal-navy'
                    : 'border-transparent text-slate-500 opacity-60 hover:opacity-80'
                }`}
              >
                <span>{role.label}</span>
                <span
                  className={`text-[10px] px-1.5 py-0.2 rounded-full font-mono ${
                    isSelected ? 'bg-legal-gold text-legal-dark font-bold' : 'bg-slate-800 text-slate-400'
                  }`}
                >
                  {count}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* 3. Paragraph Excerpts for Selected Role */}
      <div className="space-y-2.5">
        {activeParagraphs.length === 0 ? (
          <div className="p-4 rounded-lg bg-[#080E1E] border border-legal-border/40 text-center text-xs text-slate-400">
            No paragraphs classified as <strong className="text-slate-300">{activeRole}</strong> in this candidate.
          </div>
        ) : (
          activeParagraphs.map((para, idx) => (
            <div
              key={idx}
              className="p-3.5 rounded-lg bg-[#080E1E] border border-legal-border/60 space-y-2"
            >
              <div className="flex items-center justify-between text-xs">
                <span className="font-mono text-slate-400 flex items-center gap-1.5">
                  <FileText className="w-3.5 h-3.5 text-legal-gold" />
                  Paragraph #{para.paragraph_index}
                </span>
                <div className="flex items-center gap-3 text-[11px] font-mono text-slate-400">
                  <span>Confidence: {(para.confidence * 100).toFixed(1)}%</span>
                  <span>[{para.char_start} : {para.char_end}]</span>
                </div>
              </div>
              <p className="text-xs sm:text-sm text-slate-300 leading-relaxed font-sans">
                {para.text}
              </p>
            </div>
          ))
        )}
      </div>

      {/* Legal Integrity Disclaimer */}
      <div className="flex items-start gap-2 p-2.5 rounded-lg bg-slate-900/40 border border-slate-800 text-[11px] text-slate-400">
        <Info className="w-3.5 h-3.5 text-slate-400 flex-shrink-0 mt-0.5" />
        <span>
          Predicted rhetorical roles are generated via fine-tuned InLegalBERT sequence classification to accelerate legal research navigation. Predictions do not constitute legally certified factual assertions.
        </span>
      </div>
    </div>
  );
}

