import React from 'react';
import { motion } from 'framer-motion';
import { HelpCircle, Edit3, Cpu, Search, Layers, Sparkles, Compass } from 'lucide-react';

export default function HowItWorks() {
  const steps = [
    {
      num: '01',
      icon: Edit3,
      title: 'Enter your query',
      desc: 'Describe your legal question, issue, or constitutional matter in plain English or standard Indian legal terminology.',
      tag: 'User Input',
    },
    {
      num: '02',
      icon: Cpu,
      title: 'Understand the query',
      desc: 'Deterministic legal NLP components parse the query for keywords, sections (e.g. Article 21, Section 438), and statute references.',
      tag: 'Deterministic NLP',
    },
    {
      num: '03',
      icon: Search,
      title: 'Search judgments',
      desc: 'BM25 retrieves exact lexical matches while dense Sentence-Transformers capture contextual legal meaning across 70,711 chunks.',
      tag: 'Dual Retrievers',
    },
    {
      num: '04',
      icon: Layers,
      title: 'Combine results',
      desc: 'Reciprocal Rank Fusion (RRF k=60) merges lexical and semantic rankings without manual weight tuning into a balanced result list.',
      tag: 'RRF Fusion',
    },
    {
      num: '05',
      icon: Sparkles,
      title: 'Analyze judgments',
      desc: 'Fine-tuned InLegalBERT models extract 8 entity classes and segment judgment paragraphs into 7 canonical rhetorical roles.',
      tag: 'Neural Extraction',
    },
    {
      num: '06',
      icon: Compass,
      title: 'Explore results',
      desc: 'Review retrieved judgments, verified character offsets, citations, statute provisions, and mathematical retrieval explanations.',
      tag: 'Interactive Explanations',
    },
  ];

  return (
    <section id="how-it-works" className="py-20 bg-[#050A16] relative border-t border-legal-border/40">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        
        {/* Header */}
        <div className="text-center max-w-3xl mx-auto mb-16">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-legal-card border border-legal-gold/30 text-xs text-amber-300 font-mono mb-3">
            <HelpCircle className="w-3.5 h-3.5 text-legal-gold" />
            <span>Step-by-Step Architecture</span>
          </div>
          <h2 className="text-3xl sm:text-4xl font-serif font-bold text-white tracking-tight">
            How LawLingo Works
          </h2>
          <p className="text-slate-400 text-sm sm:text-base mt-3 leading-relaxed">
            From raw natural language query to evidence-backed Supreme Court precedents in six coordinated stages.
          </p>
        </div>

        {/* 6 Step Cards Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6 relative">
          {steps.map((st, idx) => {
            const Icon = st.icon;
            return (
              <motion.div
                key={idx}
                initial={{ opacity: 0, y: 20 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ duration: 0.4, delay: idx * 0.1 }}
                className="p-6 rounded-2xl bg-[#091124] border border-legal-border hover:border-legal-gold/50 transition-all space-y-3 relative group"
              >
                {/* Step number badge */}
                <div className="flex items-center justify-between">
                  <span className="font-mono text-2xl font-bold text-slate-600 group-hover:text-legal-gold transition-colors">
                    {st.num}
                  </span>
                  <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-legal-navy text-amber-300 border border-legal-gold/25">
                    {st.tag}
                  </span>
                </div>

                {/* Icon & Title */}
                <div className="flex items-center gap-2.5 pt-1">
                  <div className="p-2 rounded-lg bg-legal-navy border border-legal-gold/30 text-legal-gold">
                    <Icon className="w-4 h-4 text-legal-gold" />
                  </div>
                  <h3 className="font-serif font-bold text-lg text-white">
                    {st.title}
                  </h3>
                </div>

                {/* Description */}
                <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">
                  {st.desc}
                </p>
              </motion.div>
            );
          })}
        </div>

      </div>
    </section>
  );
}

