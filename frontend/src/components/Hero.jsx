import React from 'react';
import { motion } from 'framer-motion';
import { Sparkles, Shield, Database, FileText, ArrowRight, Zap, Clock } from 'lucide-react';
import LegalScalesAnimation from './LegalScalesAnimation';

export default function Hero({ onSelectSearchMode }) {
  const scrollToSearch = (targetBox = 'nlp') => {
    const elem = document.getElementById('search-boxes');
    if (elem) {
      elem.scrollIntoView({ behavior: 'smooth' });
    }
    if (onSelectSearchMode) {
      onSelectSearchMode(targetBox);
    }
  };

  return (
    <section id="hero" className="relative pt-28 pb-20 overflow-hidden bg-court-pattern">
      {/* Background Courtroom Grid & Accent Lines */}
      <div className="absolute inset-0 opacity-10 bg-[linear-gradient(to_right,#80808012_1px,transparent_1px),linear-gradient(to_bottom,#80808012_1px,transparent_1px)] bg-[size:32px_32px]" />
      
      {/* Subtle floating gold light streaks */}
      <div className="absolute top-1/4 left-1/4 w-96 h-96 bg-amber-500/10 rounded-full blur-3xl pointer-events-none" />
      <div className="absolute bottom-1/4 right-1/4 w-96 h-96 bg-blue-500/10 rounded-full blur-3xl pointer-events-none" />

      <div className="relative max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-12 items-center">
          
          {/* Left Column: Heading, Subtitle & Value Proposition */}
          <motion.div
            className="lg:col-span-7 space-y-6 text-center lg:text-left"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.8 }}
          >
            {/* Top Pill */}
            <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-legal-card/90 border border-legal-gold/30 text-xs text-amber-300 backdrop-blur-sm">
              <Shield className="w-3.5 h-3.5 text-legal-gold" />
              <span>Indian Supreme Court Corpus (2023–2025)</span>
            </div>

            {/* Main Title & Tagline */}
            <div>
              <h1 className="text-4xl sm:text-5xl lg:text-6xl font-serif font-extrabold tracking-tight text-white leading-tight">
                <span className="gold-gradient-text block">LawLingo</span>
                <span className="text-slate-200 text-2xl sm:text-3xl lg:text-4xl font-normal font-sans italic block mt-1">
                  Making Legal Research Smarter, Faster and Easier.
                </span>
              </h1>
            </div>

            {/* Description */}
            <p className="text-slate-300 text-base sm:text-lg leading-relaxed max-w-2xl font-normal">
              LawLingo is a legal research platform that helps users find relevant Indian Supreme Court judgments using intelligent search techniques. Enter a legal question or case-related query and discover previously decided cases that may be relevant to your research.
            </p>

            {/* Two Prominent Search Option CTA Cards */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-4">
              
              {/* Option 1: NLP Pipeline Search */}
              <motion.button
                whileHover={{ scale: 1.02 }}
                whileTap={{ scale: 0.98 }}
                onClick={() => scrollToSearch('nlp')}
                className="p-5 rounded-xl text-left bg-gradient-to-br from-[#132042] to-[#0A1226] border border-legal-gold/50 shadow-gold-glow hover:border-legal-gold transition-all group relative overflow-hidden"
              >
                <div className="absolute top-0 right-0 w-24 h-24 bg-legal-gold/10 rounded-full blur-xl pointer-events-none" />
                <div className="flex items-center justify-between mb-2">
                  <div className="p-2 rounded-lg bg-legal-gold/20 text-legal-gold">
                    <Zap className="w-5 h-5 text-legal-gold" />
                  </div>
                  <span className="px-2.5 py-0.5 rounded-full text-[11px] font-semibold tracking-wide bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                    AVAILABLE NOW
                  </span>
                </div>
                <h3 className="font-serif font-bold text-white text-lg group-hover:text-legal-gold transition-colors">
                  Search with NLP Pipeline
                </h3>
                <p className="text-xs text-slate-300 mt-1 leading-relaxed">
                  BM25 Lexical + Sentence Transformers + RRF Fusion with LegalNER &amp; Rhetorical Roles.
                </p>
                <div className="flex items-center gap-1 text-xs text-legal-gold font-medium mt-3">
                  <span>Start Legal Search</span>
                  <ArrowRight className="w-3.5 h-3.5 group-hover:translate-x-1 transition-transform" />
                </div>
              </motion.button>

              {/* Option 2: LLM Model Search (Coming Soon) */}
              <motion.div
                whileHover={{ scale: 1.01 }}
                onClick={() => scrollToSearch('llm')}
                className="p-5 rounded-xl text-left bg-gradient-to-br from-[#0F172A]/70 to-[#0B132B]/70 border border-slate-700/60 transition-all opacity-85 cursor-pointer relative"
              >
                <div className="flex items-center justify-between mb-2">
                  <div className="p-2 rounded-lg bg-amber-500/10 text-amber-400">
                    <Sparkles className="w-5 h-5 text-amber-400" />
                  </div>
                  <span className="px-2.5 py-0.5 rounded-full text-[11px] font-semibold tracking-wide bg-amber-500/20 text-amber-300 border border-amber-500/30 flex items-center gap-1">
                    <Clock className="w-3 h-3" />
                    COMING SOON
                  </span>
                </div>
                <h3 className="font-serif font-bold text-slate-300 text-lg">
                  Search with LLM
                </h3>
                <p className="text-xs text-slate-400 mt-1 leading-relaxed">
                  Conversational legal reasoning and natural dialogue query synthesis.
                </p>
                <div className="flex items-center gap-1 text-xs text-slate-500 font-medium mt-3">
                  <span>In Development</span>
                </div>
              </motion.div>

            </div>

            {/* Quick Metrics Badges */}
            <div className="pt-2 flex flex-wrap items-center justify-center lg:justify-start gap-6 text-xs text-slate-400 border-t border-legal-border/50">
              <div className="flex items-center gap-2">
                <Database className="w-4 h-4 text-legal-gold" />
                <span><strong className="text-slate-200">2,488</strong> Supreme Court Cases</span>
              </div>
              <div className="flex items-center gap-2">
                <FileText className="w-4 h-4 text-legal-gold" />
                <span><strong className="text-slate-200">70,711</strong> Indexed Passages</span>
              </div>
              <div className="flex items-center gap-2">
                <Shield className="w-4 h-4 text-legal-gold" />
                <span><strong className="text-slate-200">100%</strong> Precedent Provenance</span>
              </div>
            </div>

          </motion.div>

          {/* Right Column: Animated Legal Scales & Floating Document Cards */}
          <div className="lg:col-span-5 relative flex items-center justify-center">
            
            {/* Animated Scales Component */}
            <LegalScalesAnimation />

            {/* Floating Case Card 1 (Top Left) */}
            <motion.div
              initial={{ y: -10, opacity: 0 }}
              animate={{ y: [0, -8, 0], opacity: 1 }}
              transition={{ duration: 4.5, repeat: Infinity, ease: "easeInOut" }}
              className="absolute -top-4 -left-4 sm:left-4 p-3 rounded-lg bg-legal-card/90 border border-legal-gold/30 shadow-lg backdrop-blur-md max-w-[210px] hidden sm:block"
            >
              <div className="flex items-center gap-2 text-[10px] text-amber-300 uppercase tracking-wider font-mono">
                <FileText className="w-3 h-3 text-legal-gold" />
                <span>Article 21 • Precedent</span>
              </div>
              <p className="text-xs font-semibold text-slate-100 truncate mt-1">
                Priya Indoria v. Karnataka
              </p>
              <span className="text-[10px] text-emerald-400 block">Hybrid RRF Rank #1</span>
            </motion.div>

            {/* Floating Case Card 2 (Bottom Right) */}
            <motion.div
              initial={{ y: 10, opacity: 0 }}
              animate={{ y: [0, 8, 0], opacity: 1 }}
              transition={{ duration: 5, repeat: Infinity, ease: "easeInOut", delay: 1 }}
              className="absolute -bottom-2 -right-2 sm:right-6 p-3 rounded-lg bg-legal-card/90 border border-legal-border shadow-lg backdrop-blur-md max-w-[220px] hidden sm:block"
            >
              <div className="flex items-center gap-2 text-[10px] text-blue-300 uppercase tracking-wider font-mono">
                <Shield className="w-3 h-3 text-blue-400" />
                <span>InLegalBERT • Extracted</span>
              </div>
              <p className="text-xs font-semibold text-slate-100 truncate mt-1">
                Section 438 CrPC • Bail
              </p>
              <span className="text-[10px] text-slate-400 block">Confidence: 0.99 • Verified</span>
            </motion.div>

          </div>

        </div>
      </div>
    </section>
  );
}

