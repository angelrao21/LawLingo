import React, { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { motion } from "framer-motion";
import { ArrowRight, BookOpen, Cpu, Scale, Search, ShieldCheck } from "lucide-react";
import { api } from "../api/client";
import { usePreferences } from "../context/PreferencesContext";
import { AnimatedNumber } from "../components/MotionPrimitives";
import LadyJusticeArt from "../components/LadyJusticeArt";

export default function HomePage({ onNavigate, onLaunchQuery, onOpenCaseInWorkspace }) {
  const { t } = useTranslation();
  const { isSimple } = usePreferences();

  const [heroQuery, setHeroQuery] = useState("");
  const [stats, setStats] = useState(null);
  const [models, setModels] = useState(null);
  const [bench, setBench] = useState(null);
  const [featuredCases, setFeaturedCases] = useState([]);
  const [activeStep, setActiveStep] = useState(0);

  useEffect(() => {
    Promise.all([
      api.getDatasetsStats().catch(() => null),
      api.getModelsMetadata().catch(() => null),
      api.getBenchmarks().catch(() => null),
      api.listCases({ limit: 4, offset: 0 }).catch(() => ({ cases: [] })),
    ]).then(([ds, md, bm, cs]) => {
      setStats(ds);
      setModels(md?.models);
      setBench(bm);
      setFeaturedCases(cs?.cases || []);
    });
  }, []);

  const handleHeroSubmit = (e) => {
    e.preventDefault();
    if (heroQuery.trim()) {
      onLaunchQuery(heroQuery.trim());
    } else {
      onNavigate("workspace");
    }
  };

  const totalJudgments = stats?.corpus?.total_judgments || 2488;
  const totalChunks = stats?.corpus?.total_chunks || 70711;
  const rrAcc =
    models?.phase10_improvements?.rhetorical_roles_phase10?.test_evaluation?.accuracy ??
    models?.rhetorical_roles?.evaluation?.test_evaluation?.accuracy ??
    0.7024;
  const nerF1 = models?.legal_ner?.evaluation?.test_evaluation?.overall_f1 ?? 0.6201;
  const bestNdcg =
    bench?.phase10_research_validation?.held_out_test_comparison?.find((r) =>
      r.method.includes("Phase 7")
    )?.ndcg_at_10 ?? 0.217;

  const steps = [
    {
      num: "01",
      title: isSimple ? "Legal Reading & Discourse" : "Domain Tokenization & Rhetorical Weighting",
      simple:
        "LawLingo breaks Supreme Court judgments into passages and labels which parts are Facts, Issues, Reasoning, or Final Decisions—preserving exact statutory citations like Section 482 CrPC.",
      tech:
        "legal_tokenize() binds compound statutes (section_482, article_21, 2023_insc_30) while our full-data MiniLM Rhetorical Role classifier (70.24% Acc) weights ISSUES (1.35×) and REASONING (1.30×) over PROCEDURAL (0.65×).",
      img: "/images/legal-library.jpg",
    },
    {
      num: "02",
      title: isSimple ? "Dual NLP & Gemini Engines" : "7 LLM-Free Retrievers + 3-Stage Gemini Pipeline",
      simple:
        "Search instantaneously with classical and neural NLP—or ask Gemini to analyze facts, discover candidates, and explain why each judgment matters.",
      tech:
        "Combines BoW, TF-IDF, BM25Okapi, 384-d SBERT, RRF (k=60), Supervised Reranker v2 (NDCG@10 0.2006), and RR-Weighted Hybrid (0.2170) alongside an independent 3-stage Gemini pipeline.",
      img: "/images/hero-courthouse.jpg",
    },
    {
      num: "03",
      title: isSimple ? "Zero-Hallucination Verification" : "CorpusValidator & Temporal Safety",
      simple:
        "Every case name, citation, and passage is checked against 2,488 real Supreme Court judgments. Future decisions can be filtered out by date.",
      tech:
        "CorpusValidator verifies 100% of returned document_keys against source_lookup.parquet (citation validity 1.0000) and enforces decision_date ≤ query_date with zero future-case leakage.",
      img: "/images/legal-library.jpg",
    },
  ];

  return (
    <div className="bg-ivory-100 text-obsidian">
      {/* 1. Architectural Hero Section */}
      <section className="bg-obsidian text-ivory-100 border-b border-gold/25">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-14 sm:py-20 lg:py-24">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12 items-center">
            <div className="lg:col-span-7 space-y-7">
              <motion.div
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.4 }}
                className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-forest border border-gold/35 text-gold text-xs font-mono tracking-wide"
              >
                <Scale className="w-3.5 h-3.5" />
                <span>{t("home.badge")}</span>
              </motion.div>

              <motion.h1
                initial={{ opacity: 0, y: 16 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.5, delay: 0.08 }}
                className="font-serif text-4xl sm:text-5xl lg:text-6xl font-semibold tracking-tight text-ivory-50 leading-[1.12]"
              >
                {t("home.headline")}
              </motion.h1>

              <motion.p
                initial={{ opacity: 0, y: 14 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.5, delay: 0.16 }}
                className="text-base sm:text-lg text-muted max-w-2xl leading-relaxed"
              >
                {isSimple ? t("home.subSimple") : t("home.subTech")}
              </motion.p>

              {/* Intelligent Search Bar */}
              <motion.form
                initial={{ opacity: 0, y: 14 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.5, delay: 0.24 }}
                onSubmit={handleHeroSubmit}
                className="flex flex-col sm:flex-row gap-2.5 p-2 rounded-xl bg-forest border border-gold/30 max-w-2xl"
              >
                <div className="flex items-center gap-2.5 px-3 flex-1">
                  <Search className="w-4 h-4 text-gold shrink-0" />
                  <input
                    type="text"
                    value={heroQuery}
                    onChange={(e) => setHeroQuery(e.target.value)}
                    placeholder={t("home.searchPlaceholder")}
                    className="w-full bg-transparent text-sm text-ivory-50 placeholder:text-muted/70 focus:outline-none py-2"
                  />
                </div>
                <button
                  type="submit"
                  className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-lg bg-gold hover:bg-gold-light text-obsidian font-semibold text-sm transition-colors shrink-0"
                >
                  <span>{t("home.searchBtn")}</span>
                  <ArrowRight className="w-4 h-4" />
                </button>
              </motion.form>

              <div className="flex flex-wrap items-center gap-4 pt-1 text-sm">
                <button
                  type="button"
                  onClick={() => onNavigate("workspace")}
                  className="inline-flex items-center gap-2 text-gold hover:text-gold-light font-medium transition-colors"
                >
                  <BookOpen className="w-4 h-4" />
                  <span>{t("home.openWorkspace")}</span>
                </button>
                <span className="text-gold/30">|</span>
                <button
                  type="button"
                  onClick={() => onNavigate("behind")}
                  className="inline-flex items-center gap-2 text-ivory-200 hover:text-gold font-medium transition-colors"
                >
                  <Cpu className="w-4 h-4" />
                  <span>{t("home.exploreBehind")}</span>
                </button>
              </div>
            </div>

            <motion.div
              initial={{ opacity: 0, scale: 0.96 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.6, delay: 0.15 }}
              className="lg:col-span-5"
            >
              <LadyJusticeArt />
            </motion.div>
          </div>
        </div>
      </section>

      {/* 2. Genuine Animated Statistics Strip */}
      <section className="border-b border-obsidian/15 bg-ivory-50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10">
          <div className="grid grid-cols-2 md:grid-cols-5 gap-6 divide-y md:divide-y-0 md:divide-x divide-obsidian/10">
            <div className="pt-2 md:pt-0 md:pr-4">
              <div className="font-serif text-3xl font-bold text-obsidian">
                <AnimatedNumber value={totalJudgments} />
              </div>
              <div className="text-xs text-forest/75 mt-1 font-medium">Supreme Court Judgments</div>
            </div>
            <div className="pt-2 md:pt-0 md:px-4">
              <div className="font-serif text-3xl font-bold text-obsidian">
                <AnimatedNumber value={totalChunks} />
              </div>
              <div className="text-xs text-forest/75 mt-1 font-medium">Indexed Passages</div>
            </div>
            <div className="pt-2 md:pt-0 md:px-4">
              <div className="font-serif text-3xl font-bold text-obsidian">
                <AnimatedNumber value={rrAcc * 100} decimals={2} suffix="%" />
              </div>
              <div className="text-xs text-forest/75 mt-1 font-medium">Rhetorical Role Accuracy</div>
            </div>
            <div className="pt-2 md:pt-0 md:px-4">
              <div className="font-serif text-3xl font-bold text-obsidian">
                <AnimatedNumber value={nerF1} decimals={4} />
              </div>
              <div className="text-xs text-forest/75 mt-1 font-medium">LegalNER Micro-F1</div>
            </div>
            <div className="pt-2 md:pt-0 md:pl-4 col-span-2 md:col-span-1">
              <div className="font-serif text-3xl font-bold text-obsidian">
                <AnimatedNumber value={bestNdcg} decimals={4} />
              </div>
              <div className="text-xs text-forest/75 mt-1 font-medium">Best NLP NDCG@10</div>
            </div>
          </div>
        </div>
      </section>

      {/* 3. Interactive Storytelling: How LawLingo Works */}
      <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-16 space-y-8">
        <div className="max-w-2xl">
          <span className="text-xs font-mono uppercase tracking-[0.2em] text-gold-dark block mb-2">
            Methodology
          </span>
          <h2 className="font-serif text-3xl sm:text-4xl font-semibold text-obsidian">
            {t("home.howTitle")}
          </h2>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
          <div className="lg:col-span-7 space-y-3">
            {steps.map((st, idx) => {
              const active = activeStep === idx;
              return (
                <button
                  key={st.num}
                  type="button"
                  onClick={() => setActiveStep(idx)}
                  className={`w-full text-left p-5 rounded-xl border transition-all ${
                    active
                      ? "bg-obsidian text-ivory-100 border-gold shadow-md"
                      : "bg-ivory-50 text-obsidian border-obsidian/15 hover:border-gold"
                  }`}
                >
                  <div className="flex items-center gap-3 mb-2">
                    <span className="font-mono text-xs px-2 py-0.5 rounded bg-gold/20 text-gold">
                      {st.num}
                    </span>
                    <span className="font-serif text-lg font-semibold">{st.title}</span>
                  </div>
                  <p className={`text-sm leading-relaxed ${active ? "text-muted" : "text-forest/80"}`}>
                    {isSimple ? st.simple : st.tech}
                  </p>
                </button>
              );
            })}
          </div>

          <div className="lg:col-span-5">
            <div className="rounded-2xl overflow-hidden border border-obsidian/20 bg-obsidian shadow-lg">
              <img
                src={steps[activeStep].img}
                alt={steps[activeStep].title}
                loading="lazy"
                className="w-full h-72 sm:h-80 object-cover opacity-90 transition-opacity duration-300"
              />
              <div className="p-4 border-t border-gold/20 flex items-center justify-between text-xs text-ivory-200">
                <span className="font-mono text-gold">Stage {steps[activeStep].num}</span>
                <span className="inline-flex items-center gap-1.5">
                  <ShieldCheck className="w-3.5 h-3.5 text-gold" />
                  100% Corpus Grounded
                </span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* 4. Featured Real Judgments */}
      <section className="border-t border-obsidian/15 bg-ivory-50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-14 space-y-6">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <span className="text-xs font-mono uppercase tracking-[0.2em] text-gold-dark block mb-1">
                Verified Corpus
              </span>
              <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-obsidian">
                {t("home.featuredTitle")}
              </h2>
            </div>
            <button
              type="button"
              onClick={() => onNavigate("workspace")}
              className="text-sm font-semibold text-obsidian hover:text-gold-dark inline-flex items-center gap-1.5"
            >
              <span>{t("home.openWorkspace")}</span>
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>

          <div className="divide-y divide-obsidian/10 border-y border-obsidian/15">
            {featuredCases.map((c) => (
              <button
                key={c.document_key}
                type="button"
                onClick={() => onOpenCaseInWorkspace(c.document_key)}
                className="w-full py-4 px-2 flex flex-wrap items-center justify-between gap-3 text-left hover:bg-ivory-100/80 transition-colors group"
              >
                <div className="min-w-0 space-y-0.5">
                  <div className="font-serif text-base font-semibold text-obsidian group-hover:text-gold-dark truncate">
                    {c.case_name || c.document_key}
                  </div>
                  <div className="text-xs font-mono text-forest/70 flex flex-wrap gap-3">
                    <span>{c.document_key}</span>
                    {c.citation && <span>{c.citation}</span>}
                    {c.decision_date && <span>{c.decision_date}</span>}
                  </div>
                </div>
                <span className="text-xs font-medium text-obsidian/70 group-hover:text-obsidian inline-flex items-center gap-1 shrink-0">
                  Open in Workspace <ArrowRight className="w-3.5 h-3.5" />
                </span>
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* 5. Editorial Footer */}
      <footer className="bg-obsidian text-muted border-t border-gold/25">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 flex flex-col md:flex-row items-start md:items-center justify-between gap-6 text-xs">
          <div className="space-y-1.5 max-w-2xl">
            <div className="font-serif text-base text-ivory-100 font-semibold">LawLingo</div>
            <p className="leading-relaxed">{t("home.disclaimer")}</p>
            <p className="font-mono text-[11px] text-gold/80">
              Corpus: AWS Open Data (Indian Supreme Court 2023–2025) · Benchmarks: OpenNyAI LegalEval (SemEval 2023 Task 6)
            </p>
          </div>
          <div className="flex flex-wrap gap-4 text-ivory-200 font-medium shrink-0">
            <button type="button" onClick={() => onNavigate("home")} className="hover:text-gold">
              {t("nav3.home")}
            </button>
            <button type="button" onClick={() => onNavigate("workspace")} className="hover:text-gold">
              {t("nav3.workspace")}
            </button>
            <button type="button" onClick={() => onNavigate("behind")} className="hover:text-gold">
              {t("nav3.behind")}
            </button>
          </div>
        </div>
      </footer>
    </div>
  );
}
