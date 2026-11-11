import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { Search, Sparkles, Scale, AlertCircle, Loader2, BookOpen, Layers, CheckCircle2, Sliders, ArrowRight } from 'lucide-react';

export default function SearchBoxes({
  onSearch,
  isSearching,
  searchError,
  sampleQueries = [],
}) {
  const [nlpQuery, setNlpQuery] = useState('');
  const [llmQuery, setLlmQuery] = useState('');
  const [topK, setTopK] = useState(5);
  const [validationError, setValidationError] = useState('');

  const handleNlpSubmit = (e) => {
    e?.preventDefault();
    setValidationError('');
    const trimmed = nlpQuery.trim();
    if (!trimmed) {
      setValidationError('Please enter a legal query or question before searching.');
      return;
    }
    if (trimmed.length < 3) {
      setValidationError('Query must be at least 3 characters long.');
      return;
    }
    onSearch({ query: trimmed, topK });
  };

  const handleSampleClick = (queryText) => {
    setNlpQuery(queryText);
    setValidationError('');
    onSearch({ query: queryText, topK });
  };

  return (
    <section id="search-boxes" className="py-16 bg-[#070D1E] relative border-t border-legal-border/40">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        
        {/* Section Header */}
        <div className="text-center max-w-3xl mx-auto mb-12">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-legal-card border border-legal-gold/30 text-xs text-amber-300 font-mono mb-3">
            <Scale className="w-3.5 h-3.5 text-legal-gold" />
            <span>Dual Search Experience</span>
          </div>
          <h2 className="text-3xl sm:text-4xl font-serif font-bold text-white tracking-tight">
            Choose Your Search Method
          </h2>
          <p className="text-slate-400 text-sm sm:text-base mt-2">
            Search 2,488 verified Indian Supreme Court judgments using deterministic hybrid information retrieval, or explore our upcoming generative research assistant.
          </p>
        </div>

        {/* Dual Search Box Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8 items-start">
          
          {/* ══════════════════════════════════════════════════════════════
              SEARCH BOX 1 — NLP PIPELINE [AVAILABLE NOW]
             ══════════════════════════════════════════════════════════════ */}
          <div className="relative rounded-2xl bg-gradient-to-b from-[#131F3F] to-[#0A1226] border-2 border-legal-gold/60 p-6 sm:p-8 shadow-gold-glow flex flex-col justify-between">
            {/* Top Badge & Header */}
            <div>
              <div className="flex items-center justify-between mb-4">
                <div className="flex items-center gap-2">
                  <div className="p-2 rounded-lg bg-legal-gold/20 text-legal-gold">
                    <Search className="w-5 h-5 text-legal-gold" />
                  </div>
                  <div>
                    <h3 className="font-serif text-xl sm:text-2xl font-bold text-white">
                      Search with NLP Pipeline
                    </h3>
                    <p className="text-xs text-slate-300">
                      Primary working search system • 100% verified corpus
                    </p>
                  </div>
                </div>

                {/* Available Badge */}
                <span className="px-3 py-1 rounded-full text-xs font-bold tracking-wide bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 flex items-center gap-1.5 shadow-sm">
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                  AVAILABLE
                </span>
              </div>

              {/* Description */}
              <p className="text-slate-300 text-xs sm:text-sm leading-relaxed mb-5">
                Find relevant Indian Supreme Court judgments using keyword search, semantic search and hybrid retrieval.
              </p>

              {/* Form */}
              <form onSubmit={handleNlpSubmit} className="space-y-4">
                <div>
                  <label className="block text-xs font-medium text-slate-300 mb-1.5 font-mono uppercase tracking-wider">
                    Legal Query / Issue Description:
                  </label>
                  <textarea
                    rows={4}
                    value={nlpQuery}
                    onChange={(e) => {
                      setNlpQuery(e.target.value);
                      if (validationError) setValidationError('');
                    }}
                    placeholder="Example: Anticipatory bail and personal liberty under Article 21..."
                    className="w-full px-4 py-3 rounded-xl bg-[#080E1E] border border-legal-border/80 text-white placeholder-slate-500 focus:outline-none focus:border-legal-gold focus:ring-1 focus:ring-legal-gold transition-all text-sm sm:text-base leading-relaxed resize-none shadow-inner"
                    disabled={isSearching}
                  />
                  {validationError && (
                    <div className="flex items-center gap-1.5 text-rose-400 text-xs mt-1.5">
                      <AlertCircle className="w-3.5 h-3.5 flex-shrink-0" />
                      <span>{validationError}</span>
                    </div>
                  )}
                  {searchError && (
                    <div className="flex items-center gap-1.5 text-rose-400 text-xs mt-1.5 bg-rose-950/40 border border-rose-800/60 p-2 rounded-lg">
                      <AlertCircle className="w-3.5 h-3.5 flex-shrink-0" />
                      <span>{searchError}</span>
                    </div>
                  )}
                </div>

                {/* Controls: Top-K & Clear */}
                <div className="flex items-center justify-between text-xs text-slate-400">
                  <div className="flex items-center gap-2">
                    <Sliders className="w-3.5 h-3.5 text-legal-gold" />
                    <span>Retrieve Top:</span>
                    <select
                      value={topK}
                      onChange={(e) => setTopK(Number(e.target.value))}
                      className="bg-[#080E1E] border border-legal-border rounded px-2 py-1 text-slate-200 text-xs focus:outline-none focus:border-legal-gold"
                      disabled={isSearching}
                    >
                      <option value={3}>3 Judgments</option>
                      <option value={5}>5 Judgments (Recommended)</option>
                      <option value={10}>10 Judgments</option>
                      <option value={15}>15 Judgments</option>
                    </select>
                  </div>
                  {nlpQuery && (
                    <button
                      type="button"
                      onClick={() => setNlpQuery('')}
                      className="hover:text-slate-200 underline text-xs"
                      disabled={isSearching}
                    >
                      Clear
                    </button>
                  )}
                </div>

                {/* Submit Button */}
                <button
                  type="submit"
                  disabled={isSearching}
                  className="w-full py-3.5 px-6 rounded-xl font-serif font-bold text-base tracking-wide bg-gradient-to-r from-legal-gold via-amber-400 to-amber-600 hover:from-amber-300 hover:to-amber-500 text-legal-dark transition-all duration-200 flex items-center justify-center gap-2 shadow-gold-glow hover:shadow-lg disabled:opacity-50 disabled:cursor-not-allowed group"
                >
                  {isSearching ? (
                    <>
                      <Loader2 className="w-5 h-5 animate-spin text-legal-dark" />
                      <span>Processing Hybrid Search &amp; Neural Extraction…</span>
                    </>
                  ) : (
                    <>
                      <Search className="w-5 h-5 text-legal-dark group-hover:scale-110 transition-transform" />
                      <span>Find Relevant Judgments</span>
                    </>
                  )}
                </button>
              </form>
            </div>

            {/* Quick Sample Queries */}
            <div className="mt-6 pt-5 border-t border-legal-border/60">
              <span className="text-[11px] font-mono uppercase tracking-wider text-slate-400 block mb-2">
                Or try a curated legal research query:
              </span>
              <div className="flex flex-wrap gap-2">
                {sampleQueries.map((sq, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => handleSampleClick(sq.query)}
                    disabled={isSearching}
                    className="text-left text-xs px-2.5 py-1.5 rounded-lg bg-legal-navy/80 hover:bg-legal-navy border border-legal-border hover:border-legal-gold/50 text-slate-300 hover:text-white transition-all flex items-center gap-1.5 group"
                  >
                    <span className="w-1.5 h-1.5 rounded-full bg-legal-gold" />
                    <span className="truncate max-w-[220px]">{sq.title}</span>
                    <ArrowRight className="w-3 h-3 opacity-0 group-hover:opacity-100 transition-opacity" />
                  </button>
                ))}
              </div>
            </div>

          </div>

          {/* ══════════════════════════════════════════════════════════════
              SEARCH BOX 2 — LLM MODEL [COMING SOON]
             ══════════════════════════════════════════════════════════════ */}
          <div className="relative rounded-2xl bg-gradient-to-b from-[#0F172A]/80 to-[#080E1C]/90 border border-slate-700/60 p-6 sm:p-8 flex flex-col justify-between opacity-85">
            {/* Top Badge & Header */}
            <div>
              <div className="flex items-center justify-between mb-4">
                <div className="flex items-center gap-2">
                  <div className="p-2 rounded-lg bg-amber-500/10 text-amber-400">
                    <Sparkles className="w-5 h-5 text-amber-400" />
                  </div>
                  <div>
                    <h3 className="font-serif text-xl sm:text-2xl font-bold text-slate-300">
                      Search with LLM
                    </h3>
                    <p className="text-xs text-slate-400">
                      Generative conversational search • Future release
                    </p>
                  </div>
                </div>

                {/* Coming Soon Badge */}
                <span className="px-3 py-1 rounded-full text-xs font-bold tracking-wide bg-amber-500/20 text-amber-300 border border-amber-500/40 flex items-center gap-1.5 shadow-sm">
                  COMING SOON
                </span>
              </div>

              {/* Description */}
              <p className="text-slate-400 text-xs sm:text-sm leading-relaxed mb-5">
                An upcoming search experience designed to provide more conversational legal research assistance.
              </p>

              {/* Form (Disabled) */}
              <div className="space-y-4">
                <div>
                  <label className="block text-xs font-medium text-slate-400 mb-1.5 font-mono uppercase tracking-wider">
                    Natural Language Conversational Prompt:
                  </label>
                  <textarea
                    rows={4}
                    value={llmQuery}
                    onChange={(e) => setLlmQuery(e.target.value)}
                    placeholder="Ask a legal question in natural language... (e.g. Can an FIR be quashed if parties have entered into a valid compromise agreement?)"
                    className="w-full px-4 py-3 rounded-xl bg-[#050A14] border border-slate-800 text-slate-400 placeholder-slate-600 focus:outline-none cursor-not-allowed text-sm sm:text-base leading-relaxed resize-none shadow-inner opacity-70"
                    disabled
                  />
                </div>

                {/* Notice Card */}
                <div className="p-3.5 rounded-xl bg-amber-950/20 border border-amber-700/30 text-amber-300 text-xs leading-relaxed flex items-start gap-2.5">
                  <AlertCircle className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
                  <div>
                    <strong className="block text-amber-200 mb-0.5">Feature In Active Development</strong>
                    Generative LLM search with multi-turn conversational reasoning and automated synthesis is currently being trained. Please use the working <strong>NLP Pipeline</strong> on the left to execute legal queries against the corpus.
                  </div>
                </div>

                {/* Disabled Search Button */}
                <button
                  type="button"
                  disabled
                  className="w-full py-3.5 px-6 rounded-xl font-serif font-bold text-base tracking-wide bg-slate-800/80 border border-slate-700 text-slate-400 cursor-not-allowed flex items-center justify-center gap-2 shadow-inner"
                >
                  <Sparkles className="w-5 h-5 text-slate-400" />
                  <span>Search with LLM (Unavailable)</span>
                </button>
              </div>
            </div>

            {/* Architecture Comparison Note */}
            <div className="mt-6 pt-5 border-t border-slate-800 text-xs text-slate-400 space-y-1 font-mono">
              <div className="flex items-center gap-2 text-slate-400">
                <Layers className="w-3.5 h-3.5 text-amber-400" />
                <span>Planned LLM: Legal Dialogue Agent + Grounded RAG</span>
              </div>
              <p className="text-[11px] text-slate-400 font-sans">
                Will operate on top of the same verified 2,488 Supreme Court corpus with strict factual provenance grounding.
              </p>
            </div>

          </div>

        </div>

      </div>
    </section>
  );
}

