import React from 'react';
import { motion } from 'framer-motion';
import { BookOpen, Clock, Search, ShieldCheck, CheckCircle2, FileText, ArrowRight } from 'lucide-react';

export default function AboutSection() {
  const points = [
    {
      icon: Clock,
      title: 'Why Legal Research is Time-Consuming',
      desc: 'Indian courts generate thousands of lengthy judgments every year. Traditional keyword search often misses crucial cases if the exact legal terms differ, forcing advocates and researchers to spend hours manually reading through hundreds of pages of legal text.',
    },
    {
      icon: Search,
      title: 'How Relevant Precedents Help',
      desc: 'Under the doctrine of stare decisis, previously decided Supreme Court judgments guide future decisions. Finding the right precedent quickly helps lawyers formulate stronger arguments, understand settled legal principles, and advise clients accurately.',
    },
    {
      icon: BookOpen,
      title: 'How LawLingo Bridges the Gap',
      desc: 'LawLingo combines traditional legal keyword matching with deep semantic understanding. It understands the underlying meaning of your query, finds the most relevant passages across 2,488 Supreme Court judgments, and pinpoints key statutory sections, parties, and reasoning.',
    },
  ];

  return (
    <section id="about" className="py-20 bg-[#070D1E] relative border-t border-legal-border/40">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        
        {/* Header */}
        <div className="text-center max-w-3xl mx-auto mb-16">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-legal-card border border-legal-gold/30 text-xs text-amber-300 font-mono mb-3">
            <BookOpen className="w-3.5 h-3.5 text-legal-gold" />
            <span>Understanding The Purpose</span>
          </div>
          <h2 className="text-3xl sm:text-4xl font-serif font-bold text-white tracking-tight">
            About LawLingo
          </h2>
          <p className="text-slate-400 text-sm sm:text-base mt-3 leading-relaxed">
            Designed for lawyers, researchers, law students, and citizens seeking clear, fast, and evidence-grounded access to Indian Supreme Court jurisprudence.
          </p>
        </div>

        {/* 3 Main Narrative Cards */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
          {points.map((pt, idx) => {
            const Icon = pt.icon;
            return (
              <motion.div
                key={idx}
                initial={{ opacity: 0, y: 20 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ duration: 0.5, delay: idx * 0.15 }}
                className="p-8 rounded-2xl bg-gradient-to-b from-legal-card to-[#091124] border border-legal-border/80 hover:border-legal-gold/50 transition-all space-y-4 group"
              >
                <div className="w-12 h-12 rounded-xl bg-legal-navy border border-legal-gold/30 flex items-center justify-center text-legal-gold group-hover:scale-110 transition-transform shadow-md">
                  <Icon className="w-6 h-6 text-legal-gold" />
                </div>
                <h3 className="font-serif font-bold text-xl text-white group-hover:text-amber-200 transition-colors">
                  {pt.title}
                </h3>
                <p className="text-slate-300 text-sm leading-relaxed">
                  {pt.desc}
                </p>
              </motion.div>
            );
          })}
        </div>

        {/* Trust & Provenance Callout Banner */}
        <div className="mt-14 p-6 sm:p-8 rounded-2xl bg-gradient-to-r from-[#111C3A] via-[#0D1630] to-[#0A1226] border border-legal-gold/30 flex flex-col md:flex-row items-center justify-between gap-6">
          <div className="flex items-center gap-4">
            <div className="w-12 h-12 rounded-full bg-emerald-500/20 border border-emerald-500/40 flex items-center justify-center flex-shrink-0">
              <ShieldCheck className="w-6 h-6 text-emerald-400" />
            </div>
            <div>
              <h4 className="font-serif font-bold text-white text-lg">
                Factual Precedent Provenance — Zero Hallucination
              </h4>
              <p className="text-xs text-slate-300 max-w-2xl mt-0.5">
                Every retrieved case, cited statute, and quoted paragraph is directly linked to an authentic Supreme Court document on disk with exact character offsets. No synthetic judgments are ever generated.
              </p>
            </div>
          </div>
          <a
            href="#search-boxes"
            className="px-5 py-2.5 rounded-xl text-xs font-serif font-bold bg-legal-gold hover:bg-amber-300 text-legal-dark transition-all flex items-center gap-2 whitespace-nowrap shadow-gold-glow"
          >
            <span>Try Legal Search</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </a>
        </div>

      </div>
    </section>
  );
}

