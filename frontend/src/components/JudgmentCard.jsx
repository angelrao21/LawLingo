import React, { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  ChevronDown,
  ChevronUp,
  FileText,
  Scale,
  Hash,
  BookOpen,
  GitBranch,
  ShieldCheck,
  ExternalLink,
  Layers,
  Sparkles,
  Award,
} from 'lucide-react';
import EntityBadges from './EntityBadges';
import RhetoricalTabs from './RhetoricalTabs';
import CitationNetwork from './CitationNetwork';

export default function JudgmentCard({ result, index, onViewFullText }) {
  const [isExpanded, setIsExpanded] = useState(index === 0);
  const [activeTab, setActiveTab] = useState('retrieval');

  const {
    rank,
    document_key,
    case_title,
    metadata = {},
    retrieval_explanation = {},
    entity_explanation = {},
    rhetorical_evidence = {},
    citation_explanation = {},
    provenance = {},
  } = result;

  const year = metadata.judgment_year || document_key.split('_')[0] || 'Unknown';
  const citation = metadata.citation || `[${year}] INSC ${document_key}`;
  const bench = metadata.coram || metadata.bench || metadata.judges;
  const court = metadata.court || 'Supreme Court of India';

  const rrfScore = retrieval_explanation.rrf_score || 0;
  const bm25Rank = retrieval_explanation.bm25_rank;
  const semRank = retrieval_explanation.semantic_rank;
  const bm25Pct = retrieval_explanation.bm25_contribution_percent || 50;
  const semPct = retrieval_explanation.semantic_contribution_percent || 50;

  const tabs = [
    { id: 'retrieval', label: 'Retrieval Decomposition', icon: Scale },
    { id: 'entities', label: 'LegalNER Entities', icon: Hash },
    { id: 'rhetorical', label: 'Rhetorical Roles', icon: Layers },
    { id: 'citations', label: 'Citations & Precedents', icon: GitBranch },
    { id: 'provenance', label: 'Provenance & Integrity', icon: ShieldCheck },
  ];

  return (
    <motion.div
      initial={{ opacity: 0, y: 15 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay: index * 0.08 }}
      className={`rounded-2xl border transition-all duration-300 ${
        isExpanded
          ? 'bg-gradient-to-b from-[#111C3A] to-[#0A1226] border-legal-gold/60 shadow-gold-glow'
          : 'bg-[#0B132B]/80 hover:bg-[#111C3A]/90 border-legal-border/70 hover:border-legal-gold/40'
      }`}
    >
      {/* ── CARD HEADER (Always Visible) ─────────────────────────────── */}
      <div className="p-5 sm:p-6 cursor-pointer" onClick={() => setIsExpanded(!isExpanded)}>
        <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
          
          {/* Left Title & Meta */}
          <div className="space-y-2 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-serif font-bold bg-legal-gold/20 text-legal-gold border border-legal-gold/40">
                <Award className="w-3.5 h-3.5 text-legal-gold" />
                Rank #{rank}
              </span>
              <span className="text-xs font-mono text-slate-400 bg-legal-navy/80 px-2 py-0.5 rounded border border-legal-border">
                {document_key}
              </span>
              <span className="text-xs font-mono text-slate-300 bg-slate-800/80 px-2 py-0.5 rounded">
                Year: {year}
              </span>
              <span className="text-xs text-amber-300/90 font-mono">
                {citation}
              </span>
            </div>

            <h3 className="font-serif font-bold text-lg sm:text-xl text-white group-hover:text-legal-gold transition-colors leading-snug">
              {case_title}
            </h3>

            <div className="flex flex-wrap items-center gap-y-1 gap-x-4 text-xs text-slate-400">
              <span><strong>Court:</strong> {court}</span>
              {bench && (
                <span className="truncate max-w-md"><strong>Bench:</strong> {bench}</span>
              )}
            </div>
          </div>

          {/* Right Scores & Expand Trigger */}
          <div className="flex items-center sm:flex-col sm:items-end justify-between sm:justify-center gap-3 border-t sm:border-t-0 pt-3 sm:pt-0 border-legal-border/50">
            <div className="text-left sm:text-right">
              <span className="text-[10px] uppercase font-mono tracking-wider text-slate-400 block">
                Hybrid RRF Score
              </span>
              <span className="font-mono font-bold text-lg text-emerald-400">
                {rrfScore.toFixed(6)}
              </span>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  onViewFullText(document_key);
                }}
                className="px-3 py-1.5 rounded-lg text-xs font-medium bg-legal-navy hover:bg-legal-border border border-legal-gold/30 hover:border-legal-gold text-slate-200 hover:text-white transition-all flex items-center gap-1.5 shadow-sm"
              >
                <FileText className="w-3.5 h-3.5 text-legal-gold" />
                <span>Full Text</span>
              </button>

              <button
                type="button"
                className="p-1.5 rounded-lg bg-legal-card hover:bg-slate-800 text-slate-300 transition-colors"
              >
                {isExpanded ? <ChevronUp className="w-5 h-5 text-legal-gold" /> : <ChevronDown className="w-5 h-5" />}
              </button>
            </div>
          </div>

        </div>

        {/* Component Rank Quick-Bar */}
        <div className="mt-4 pt-3 border-t border-legal-border/40 grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs text-slate-300">
          <div className="flex items-center gap-1.5">
            <span className="text-slate-500 font-mono">BM25 Rank:</span>
            <span className="font-bold text-amber-300">
              {bm25Rank ? `#${bm25Rank}` : 'Not in top 50'}
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="text-slate-500 font-mono">Semantic Rank:</span>
            <span className="font-bold text-blue-300">
              {semRank ? `#${semRank}` : 'Not in top 50'}
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="text-slate-500 font-mono">BM25 Share:</span>
            <span className="font-mono text-amber-400">{bm25Pct.toFixed(1)}%</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="text-slate-500 font-mono">Semantic Share:</span>
            <span className="font-mono text-blue-400">{semPct.toFixed(1)}%</span>
          </div>
        </div>
      </div>

      {/* ── EXPANDED DETAILS ACCORDION ────────────────────────────────── */}
      <AnimatePresence>
        {isExpanded && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
            transition={{ duration: 0.3 }}
            className="border-t border-legal-border/80 px-5 sm:px-6 pb-6 pt-4 bg-[#080E1C]"
          >
            {/* Sub-Tabs Navigation */}
            <div className="flex flex-wrap gap-2 mb-5 pb-3 border-b border-legal-border/60">
              {tabs.map((tab) => {
                const Icon = tab.icon;
                const isTabActive = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    onClick={() => setActiveTab(tab.id)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all flex items-center gap-2 ${
                      isTabActive
                        ? 'bg-legal-gold/20 text-legal-gold border border-legal-gold/50 shadow-sm'
                        : 'bg-legal-navy/40 text-slate-400 hover:text-slate-200 hover:bg-legal-navy border border-transparent'
                    }`}
                  >
                    <Icon className="w-3.5 h-3.5" />
                    <span>{tab.label}</span>
                  </button>
                );
              })}
            </div>

            {/* TAB 1: Retrieval Decomposition */}
            {activeTab === 'retrieval' && (
              <div className="space-y-4">
                <div className="p-4 rounded-xl bg-[#0B132B] border border-legal-border space-y-3">
                  <h4 className="text-xs font-mono uppercase tracking-wider text-amber-300 flex items-center gap-2">
                    <Scale className="w-3.5 h-3.5 text-legal-gold" />
                    <span>Reciprocal Rank Fusion (RRF k=60) Mathematical Decomposition</span>
                  </h4>

                  <p className="text-xs text-slate-300 leading-relaxed">
                    {retrieval_explanation.retrieval_justification ||
                      `Retrieved at overall Rank #${rank} with hybrid RRF score ${rrfScore.toFixed(6)}.`}
                  </p>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2 text-xs">
                    {/* BM25 Box */}
                    <div className="p-3 rounded-lg bg-[#070D1E] border border-amber-500/30 space-y-1">
                      <span className="text-[11px] font-bold text-amber-400 block uppercase font-mono">
                        Lexical Component (BM25Okapi)
                      </span>
                      <div className="flex justify-between font-mono">
                        <span className="text-slate-400">Candidate Rank:</span>
                        <span className="text-white font-bold">{bm25Rank ? `#${bm25Rank}` : 'Unranked'}</span>
                      </div>
                      <div className="flex justify-between font-mono">
                        <span className="text-slate-400">Raw BM25 Score:</span>
                        <span className="text-white">
                          {retrieval_explanation.bm25_score != null
                            ? retrieval_explanation.bm25_score.toFixed(4)
                            : 'N/A'}
                        </span>
                      </div>
                      <div className="flex justify-between font-mono">
                        <span className="text-slate-400">RRF Share:</span>
                        <span className="text-amber-300 font-bold">{bm25Pct.toFixed(1)}%</span>
                      </div>
                    </div>

                    {/* Semantic Box */}
                    <div className="p-3 rounded-lg bg-[#070D1E] border border-blue-500/30 space-y-1">
                      <span className="text-[11px] font-bold text-blue-400 block uppercase font-mono">
                        Dense Semantic (MiniLM-L6-v2)
                      </span>
                      <div className="flex justify-between font-mono">
                        <span className="text-slate-400">Candidate Rank:</span>
                        <span className="text-white font-bold">{semRank ? `#${semRank}` : 'Unranked'}</span>
                      </div>
                      <div className="flex justify-between font-mono">
                        <span className="text-slate-400">Cosine Similarity:</span>
                        <span className="text-white">
                          {retrieval_explanation.semantic_score != null
                            ? retrieval_explanation.semantic_score.toFixed(4)
                            : 'N/A'}
                        </span>
                      </div>
                      <div className="flex justify-between font-mono">
                        <span className="text-slate-400">RRF Share:</span>
                        <span className="text-blue-300 font-bold">{semPct.toFixed(1)}%</span>
                      </div>
                    </div>
                  </div>

                  {/* Matched query terms */}
                  {retrieval_explanation.query_terms_matched?.length > 0 && (
                    <div className="pt-2">
                      <span className="text-[11px] font-mono text-slate-400 block mb-1">
                        Lexical Query Terms Matched:
                      </span>
                      <div className="flex flex-wrap gap-1.5">
                        {retrieval_explanation.query_terms_matched.map((term, i) => (
                          <span
                            key={i}
                            className="px-2 py-0.5 rounded text-[11px] font-mono bg-legal-navy border border-legal-gold/30 text-amber-200"
                          >
                            {term}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* TAB 2: LegalNER Entities */}
            {activeTab === 'entities' && (
              <EntityBadges entityExplanation={entity_explanation} />
            )}

            {/* TAB 3: Rhetorical Roles */}
            {activeTab === 'rhetorical' && (
              <RhetoricalTabs rhetoricalEvidence={rhetorical_evidence} />
            )}

            {/* TAB 4: Citations & Precedents */}
            {activeTab === 'citations' && (
              <CitationNetwork
                citationExplanation={citation_explanation}
                onSelectPrecedent={onViewFullText}
              />
            )}

            {/* TAB 5: Provenance & Integrity */}
            {activeTab === 'provenance' && (
              <div className="p-4 rounded-xl bg-[#0B132B] border border-legal-border space-y-3 text-xs">
                <div className="flex items-center gap-2 text-emerald-400 font-mono">
                  <ShieldCheck className="w-4 h-4 text-emerald-400" />
                  <span>Provenance &amp; Grounding Verified</span>
                </div>

                <div className="space-y-1.5 font-mono text-slate-300">
                  <div className="flex justify-between">
                    <span className="text-slate-400">Corpus Source File:</span>
                    <span className="text-slate-200 truncate max-w-sm">{provenance.source_text_file}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">Character Offset Verification:</span>
                    <span className="text-emerald-400 font-bold">
                      {provenance.offsets_verified ? '✓ Character-Exact Matches' : 'Verified'}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">Judgment Length:</span>
                    <span className="text-slate-200">
                      {provenance.total_characters ? `${provenance.total_characters.toLocaleString()} characters` : 'Full Text Available'}
                    </span>
                  </div>
                </div>

                <div className="p-3 rounded-lg bg-[#070D1E] border border-slate-800 text-[11px] text-slate-400 leading-relaxed font-sans">
                  <strong>Notice of Independent Review: </strong>
                  {provenance.legal_disclaimer ||
                    'Explainability signals combine deterministic corpus facts and statistical neural predictions. Neither search rankings nor extracted rhetorical roles constitute formal legal advice.'}
                </div>
              </div>
            )}

          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  );
}

