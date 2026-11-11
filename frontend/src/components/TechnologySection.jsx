import React from 'react';
import { motion } from 'framer-motion';
import { Cpu, Search, Hash, Layers, GitBranch, ShieldAlert, Sparkles, CheckCircle2 } from 'lucide-react';

export default function TechnologySection() {
  const modules = [
    {
      title: 'Hybrid Retrieval Engine',
      subtitle: 'BM25 + Semantic via Reciprocal Rank Fusion',
      icon: Search,
      badge: 'Information Retrieval',
      items: [
        {
          name: 'BM25Okapi Lexical Matching',
          desc: 'Finds judgments using exact statutory terms, case names, and specific phrases (k1=1.5, b=0.75).',
        },
        {
          name: 'Dense Semantic Vector Search',
          desc: 'Finds judgments based on underlying legal meaning using all-MiniLM-L6-v2 embeddings (384 dimensions), even when different words are used.',
        },
        {
          name: 'Reciprocal Rank Fusion (RRF)',
          desc: 'Combines both rankings via RRF score RRF(d) = Σ 1 / (60 + rank), eliminating manual score weighting biases.',
        },
      ],
    },
    {
      title: 'LegalNER (Named Entity Recognition)',
      subtitle: 'InLegalBERT Token Classification for Indian Law',
      icon: Hash,
      badge: '8 Entity Classes',
      items: [
        {
          name: 'Parties & Persons',
          desc: 'Detects petitioners, respondents, advocates, and individual actors in litigation.',
        },
        {
          name: 'Courts & Authorities',
          desc: 'Recognizes Supreme Court, High Courts, Tribunals, and governmental bodies.',
        },
        {
          name: 'Statutes & Sections',
          desc: 'Extracts Indian Penal Code, CrPC, CPC, Special Acts, and specific Articles/Sections.',
        },
        {
          name: 'Citations & Dates',
          desc: 'Extracts official SCR, INSC, SCC, and AIR reporter citations alongside relevant judgment dates.',
        },
      ],
    },
    {
      title: 'Rhetorical Role Classification',
      subtitle: 'InLegalBERT Sequence Classification for Legal Discourse',
      icon: Layers,
      badge: '7 Discourse Roles',
      items: [
        {
          name: 'Facts & Evidence',
          desc: 'Identifies contextual background facts and material evidence tendered before the trial court.',
        },
        {
          name: 'Issues & Arguments',
          desc: 'Highlights legal questions framed for determination and adversarial submissions made by counsel.',
        },
        {
          name: 'Reasoning (Ratio Decidendi)',
          desc: 'Isolates the judicial rationale, precedent interpretation, and legal principles applied by the bench.',
        },
        {
          name: 'Decision & Procedural',
          desc: 'Pins down final operative orders (e.g. appeal allowed, bail granted) and formal procedural history.',
        },
      ],
    },
    {
      title: 'Legal Intelligence & Explainability',
      subtitle: 'Deterministic Normalization & Precedent Graphs',
      icon: GitBranch,
      badge: 'Evidence Layer',
      items: [
        {
          name: 'Citation Graph Resolution',
          desc: 'Extracts intra-corpus case-to-case citations, resolving references against 2,488 indexed judgments.',
        },
        {
          name: 'Deterministic Normalization',
          desc: 'Normalizes informal references (e.g. "IPC" → "Indian Penal Code, 1860"; "HC of Delhi" → "High Court of Delhi").',
        },
        {
          name: 'Mathematical Decomposition',
          desc: 'Explains exactly why a judgment was retrieved with individual BM25 and Semantic rank percentages.',
        },
      ],
    },
  ];

  return (
    <section id="technology" className="py-20 bg-[#070D1E] relative border-t border-legal-border/40">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        
        {/* Header */}
        <div className="text-center max-w-3xl mx-auto mb-16">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-legal-card border border-legal-gold/30 text-xs text-amber-300 font-mono mb-3">
            <Cpu className="w-3.5 h-3.5 text-legal-gold" />
            <span>Under The Hood</span>
          </div>
          <h2 className="text-3xl sm:text-4xl font-serif font-bold text-white tracking-tight">
            LawLingo Technology Stack
          </h2>
          <p className="text-slate-400 text-sm sm:text-base mt-3 leading-relaxed">
            Engineered with specialized legal domain NLP models and deterministic retrieval algorithms — zero ungrounded generative hallucination.
          </p>
        </div>

        {/* 4 Tech Cards Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          {modules.map((mod, idx) => {
            const Icon = mod.icon;
            return (
              <motion.div
                key={idx}
                initial={{ opacity: 0, y: 20 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ duration: 0.5, delay: idx * 0.12 }}
                className="p-8 rounded-2xl bg-[#0A1226] border border-legal-border hover:border-legal-gold/40 transition-all space-y-6 flex flex-col justify-between"
              >
                <div>
                  <div className="flex items-center justify-between mb-3">
                    <div className="flex items-center gap-2.5">
                      <div className="p-2.5 rounded-xl bg-legal-navy border border-legal-gold/30 text-legal-gold">
                        <Icon className="w-5 h-5 text-legal-gold" />
                      </div>
                      <div>
                        <h3 className="font-serif font-bold text-xl text-white">
                          {mod.title}
                        </h3>
                        <p className="text-xs text-amber-300/90 font-mono">
                          {mod.subtitle}
                        </p>
                      </div>
                    </div>
                    <span className="px-2.5 py-1 rounded-full text-[10px] font-mono bg-legal-navy border border-legal-gold/25 text-amber-300">
                      {mod.badge}
                    </span>
                  </div>

                  <div className="space-y-3.5 pt-2">
                    {mod.items.map((it, i) => (
                      <div key={i} className="space-y-1">
                        <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
                          <CheckCircle2 className="w-3.5 h-3.5 text-legal-gold flex-shrink-0" />
                          <span>{it.name}</span>
                        </div>
                        <p className="text-xs text-slate-400 pl-5 leading-relaxed">
                          {it.desc}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
              </motion.div>
            );
          })}
        </div>

        {/* System Capabilities Disclaimer Banner */}
        <div className="mt-12 p-5 rounded-2xl bg-slate-900/60 border border-slate-800 text-xs text-slate-400 leading-relaxed flex items-start gap-3">
          <ShieldAlert className="w-5 h-5 text-amber-400 flex-shrink-0 mt-0.5" />
          <div>
            <strong className="text-slate-300 block mb-1">Scientific Transparency &amp; System Limitations Notice:</strong>
            These NLP and information retrieval models provide research assistance capabilities. Extracted entities, predicted rhetorical roles, and relevance scores are automated outputs designed to accelerate document review. They do not constitute certified legal conclusions or legal advice. Every precedent and provision should be independently verified in the authoritative judgment text.
          </div>
        </div>

      </div>
    </section>
  );
}

