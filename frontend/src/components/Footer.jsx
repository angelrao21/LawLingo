import React from 'react';
import { Scale, ShieldCheck, Heart } from 'lucide-react';

export default function Footer() {
  return (
    <footer className="bg-[#050A14] border-t border-legal-border/60 text-slate-400 text-xs py-12">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 space-y-8">
        
        {/* Top Info */}
        <div className="grid grid-cols-1 md:grid-cols-4 gap-8">
          
          {/* Brand */}
          <div className="space-y-3 md:col-span-2">
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-lg bg-legal-navy border border-legal-gold/40 flex items-center justify-center">
                <Scale className="w-4 h-4 text-legal-gold" />
              </div>
              <span className="font-serif text-xl font-bold text-white tracking-wide">
                LawLingo
              </span>
            </div>
            <p className="text-xs text-slate-400 leading-relaxed max-w-sm">
              An evidence-grounded legal research intelligence framework designed for the Supreme Court of India corpus (2023–2025). Built with hybrid information retrieval, InLegalBERT models, and deterministic citation networks.
            </p>
          </div>

          {/* Core Technologies */}
          <div className="space-y-2">
            <h4 className="font-serif font-bold text-slate-200 uppercase tracking-wider text-xs">
              Technology Stack
            </h4>
            <ul className="space-y-1.5 text-slate-400 font-mono text-[11px]">
              <li>• InLegalBERT (NER &amp; Rhetorical Roles)</li>
              <li>• BM25Okapi (k1=1.5, b=0.75)</li>
              <li>• all-MiniLM-L6-v2 (384-dim Embeddings)</li>
              <li>• Reciprocal Rank Fusion (k=60)</li>
              <li>• Python FastAPI Backend</li>
              <li>• React + Vite + Tailwind + Framer</li>
            </ul>
          </div>

          {/* Quick Links */}
          <div className="space-y-2">
            <h4 className="font-serif font-bold text-slate-200 uppercase tracking-wider text-xs">
              Corpus Coverage
            </h4>
            <ul className="space-y-1.5 text-slate-400 text-xs">
              <li>• 2,488 Supreme Court Judgments</li>
              <li>• 70,711 Searchable Passages</li>
              <li>• Calendar Years 2023, 2024, 2025</li>
              <li>• Zero Generative Hallucination</li>
            </ul>
          </div>

        </div>

        {/* Mandatory Legal Disclaimer Banner */}
        <div className="p-4 rounded-xl bg-[#080E1C] border border-legal-border/70 text-slate-400 text-xs leading-relaxed">
          <p className="text-center sm:text-left">
            <strong className="text-slate-300">Mandatory Research Disclaimer: </strong>
            LawLingo is a legal research assistance tool. Its results are intended for research and informational purposes only and do not constitute legal advice. Retrieved judgments should be independently reviewed and verified.
          </p>
        </div>

        {/* Bottom copyright */}
        <div className="pt-6 border-t border-legal-border/40 flex flex-col sm:flex-row items-center justify-between gap-4 text-[11px] text-slate-400">
          <div>
            © {new Date().getFullYear()} LawLingo — Legal Document Intelligence Framework. All rights reserved.
          </div>
          <div className="flex items-center gap-1 font-mono">
            <span>Supreme Court of India Jurisprudence Engine</span>
          </div>
        </div>

      </div>
    </footer>
  );
}

