import React, { Suspense, lazy, useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import {
  ArrowRight,
  BookOpen,
  Cpu,
  Scale,
  Search,
  Sparkles,
} from "lucide-react";
import { api } from "../api/client";
import { usePreferences } from "../context/PreferencesContext";
import { AnimatedNumber } from "../components/MotionPrimitives";
import MagneticButton from "../components/MagneticButton";
import LadyJusticeArt from "../components/LadyJusticeArt";
import CitationUniverse from "../components/CitationUniverse";

gsap.registerPlugin(ScrollTrigger);

const HeroScales3D = lazy(() => import("../components/HeroScales3D"));

const PIPELINE_STAGES = [
  {
    id: "question",
    title: "1. User Question",
    sampleIn: '"Can High Court quash an FIR under Section 482 CrPC?"',
    sampleOut: "Raw legal query + optional decision_date cutoff",
    note: "Supports English, Hindi, and Spanish inputs.",
  },
  {
    id: "tokenize",
    title: "2. Legal Tokenization",
    sampleIn: '"Section 482 CrPC"',
    sampleOut: "['section_482', 'section', '482', 'crpc', 'quash', 'fir']",
    note: "legal_tokenize() preserves statutory & citation compounds.",
  },
  {
    id: "ner",
    title: "3. Legal NER (8 Classes)",
    sampleIn: '"High Court ... Section 482 CrPC"',
    sampleOut: "COURT: High Court | SECTION: Section 482 | STATUTE: CrPC",
    note: "Fine-tuned all-MiniLM-L6-v2 BIO tagger (0.6201 Micro-F1).",
  },
  {
    id: "embed",
    title: "4. 384-D Embeddings",
    sampleIn: '"quash FIR abuse of process"',
    sampleOut: "[0.0412, -0.0891, 0.1204, ... 384 dims]",
    note: "Dense cosine search over 70,711 Supreme Court chunks.",
  },
  {
    id: "retrieve",
    title: "5. Hybrid Retrieval & RR",
    sampleIn: "BM25 + SBERT + RRF (k=60)",
    sampleOut: "ISSUES (1.35x), REASONING (1.30x), PROCEDURAL (0.65x)",
    note: "Phase 7 validation-tuned RR-Only hybrid (0.2170 NDCG@10).",
  },
  {
    id: "validate",
    title: "6. Citation Validation",
    sampleIn: "Candidate document_keys",
    sampleOut: "Verified against 2,488 source_lookup.parquet records",
    note: "Blocks hallucinated cases & future decision dates.",
  },
  {
    id: "answer",
    title: "7. Grounded Answer",
    sampleIn: "Top-K verified judgments + passages",
    sampleOut: "2023_INSC_1004 · Pages 4–5 · Verified Citations",
    note: "Shows exact supporting excerpts without fabricating law.",
  },
];

export default function HomePage({ onNavigate, onLaunchQuery, onOpenCaseInWorkspace }) {
  const { t } = useTranslation();
  const { isSimple } = usePreferences();

  const rootRef = useRef(null);
  const ch1Ref = useRef(null);
  const ch2Ref = useRef(null);

  const [heroQuery, setHeroQuery] = useState("");
  const [stats, setStats] = useState(null);
  const [models, setModels] = useState(null);
  const [bench, setBench] = useState(null);
  const [samples, setSamples] = useState([]);
  const [activeStage, setActiveStage] = useState(0);

  useEffect(() => {
    Promise.all([
      api.getDatasetsStats().catch(() => null),
      api.getModelsMetadata().catch(() => null),
      api.getBenchmarks().catch(() => null),
      api.getSampleQueries().catch(() => []),
    ]).then(([ds, md, bm, sq]) => {
      setStats(ds);
      setModels(md?.models);
      setBench(bm);
      setSamples(Array.isArray(sq) ? sq : []);
    });
  }, []);

  useEffect(() => {
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
    if (reduced) return;

    const ctx = gsap.context(() => {
      // Chapter 1: Scattered fragments align into clarity on scroll
      gsap.fromTo(
        ".ch1-fragment",
        { y: 28, opacity: 0.45, rotate: (i) => (i % 2 === 0 ? -4 : 4) },
        {
          y: 0,
          opacity: 1,
          rotate: 0,
          stagger: 0.08,
          ease: "power2.out",
          scrollTrigger: {
            trigger: ch1Ref.current,
            start: "top 80%",
            end: "center 45%",
            scrub: 0.6,
          },
        }
      );

      // Chapter 2: Kinetic oversized headline reveal
      gsap.fromTo(
        ".ch2-kinetic",
        { y: 36, opacity: 0 },
        {
          y: 0,
          opacity: 1,
          duration: 0.75,
          stagger: 0.12,
          ease: "power3.out",
          scrollTrigger: {
            trigger: ch2Ref.current,
            start: "top 78%",
          },
        }
      );
    }, rootRef);

    return () => ctx.revert();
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

  return (
    <div ref={rootRef} className="bg-ivory-100 text-obsidian">
      {/* HERO SECTION */}
      <section className="bg-obsidian text-ivory-100 border-b border-gold/25">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12 sm:py-20">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-center">
            <div className="lg:col-span-7 space-y-6">
              <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-forest border border-gold/35 text-gold text-xs font-mono tracking-wide">
                <Scale className="w-3.5 h-3.5" />
                <span>{t("home.badge")}</span>
              </div>

              <h1 className="font-serif text-4xl sm:text-5xl lg:text-6xl font-semibold tracking-tight text-ivory-50 leading-[1.1]">
                {t("home.headline")}
              </h1>

              <p className="text-base sm:text-lg text-muted max-w-2xl leading-relaxed">
                {isSimple ? t("home.subSimple") : t("home.subTech")}
              </p>

              <form
                onSubmit={handleHeroSubmit}
                className="flex flex-col sm:flex-row gap-2.5 p-2 rounded-xl bg-forest border border-gold/35 max-w-2xl"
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
                <MagneticButton
                  type="submit"
                  className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-lg bg-gold hover:bg-gold-light text-obsidian font-semibold text-sm transition-colors shrink-0"
                >
                  <span>{t("home.searchBtn")}</span>
                  <ArrowRight className="w-4 h-4" />
                </MagneticButton>
              </form>

              <div className="flex flex-wrap items-center gap-4 pt-1 text-sm">
                <button
                  type="button"
                  onClick={() => onNavigate("workspace")}
                  className="inline-flex items-center gap-2 text-gold hover:text-gold-light font-medium"
                >
                  <BookOpen className="w-4 h-4" />
                  <span>{t("home.openWorkspace")}</span>
                </button>
                <span className="text-gold/30">|</span>
                <button
                  type="button"
                  onClick={() => onNavigate("behind")}
                  className="inline-flex items-center gap-2 text-ivory-200 hover:text-gold font-medium"
                >
                  <Cpu className="w-4 h-4" />
                  <span>{t("home.exploreBehind")}</span>
                </button>
              </div>
            </div>

            <div className="lg:col-span-5">
              <Suspense fallback={<LadyJusticeArt />}>
                <HeroScales3D />
              </Suspense>
            </div>
          </div>
        </div>
      </section>

      {/* CHAPTER 01 — THE COMPLEXITY OF LAW */}
      <section ref={ch1Ref} className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-16 sm:py-20 space-y-8">
        <div className="max-w-2xl space-y-2">
          <span className="font-mono text-xs uppercase tracking-[0.22em] text-gold-dark">
            Chapter 01 · The Complexity of Law
          </span>
          <h2 className="font-serif text-3xl sm:text-4xl font-semibold text-obsidian">
            Thousands of pages of dense citations, transformed into structured legal clarity.
          </h2>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {[
            { tag: "FACTS", sample: "Appellant challenged High Court order under Art. 226..." },
            { tag: "ISSUES", sample: "Whether Section 482 CrPC applies post-chargesheet?" },
            { tag: "REASONING", sample: "Ratio decidendi: inherent powers prevent abuse of process..." },
            { tag: "DECISION", sample: "Appeal allowed; impugned criminal proceedings quashed." },
          ].map((item, i) => (
            <div
              key={item.tag}
              className="ch1-fragment p-5 rounded-xl bg-ivory-50 border border-obsidian/15 space-y-2.5"
            >
              <span className="inline-block px-2.5 py-0.5 rounded-full bg-obsidian text-gold font-mono text-[10px]">
                {item.tag}
              </span>
              <p className="text-sm text-forest leading-relaxed">{item.sample}</p>
            </div>
          ))}
        </div>
      </section>

      {/* CHAPTER 02 — INTELLIGENCE MEETS JUSTICE */}
      <section ref={ch2Ref} className="bg-obsidian text-ivory-100 border-y border-gold/25">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-16 sm:py-20 space-y-10">
          <div className="space-y-3 max-w-3xl">
            <span className="ch2-kinetic block font-mono text-xs uppercase tracking-[0.22em] text-gold">
              Chapter 02 · Intelligence Meets Justice
            </span>
            <h2 className="ch2-kinetic font-serif text-3xl sm:text-5xl font-semibold text-ivory-50 leading-tight">
              Two independent engines. Zero fabricated law.
            </h2>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="p-6 rounded-2xl bg-forest border border-gold/25 space-y-3">
              <div className="font-mono text-xs text-gold">ENGINE 01 · DETERMINISTIC NLP</div>
              <h3 className="font-serif text-2xl font-semibold text-ivory-50">
                7 LLM-Free Retrievers
              </h3>
              <p className="text-sm text-muted leading-relaxed">
                BoW, TF-IDF, BM25 (`legal_tokenize`), 384-d SBERT, RRF (`k=60`), Supervised Reranker v2, and Rhetorical-Role Weighted Hybrid—running in ~220–970 ms offline.
              </p>
            </div>
            <div className="p-6 rounded-2xl bg-forest border border-gold/25 space-y-3">
              <div className="font-mono text-xs text-gold">ENGINE 02 · CORPUS-VALIDATED LLM</div>
              <h3 className="font-serif text-2xl font-semibold text-ivory-50">
                3-Stage Gemini Pipeline
              </h3>
              <p className="text-sm text-muted leading-relaxed">
                Extracts legal issues, validates every candidate against `source_lookup.parquet` (`1.0000` citation validity), and explains relevance with strict fallback labeling.
              </p>
            </div>
          </div>

          {/* Genuine Animated Statistics */}
          <div className="grid grid-cols-2 md:grid-cols-5 gap-6 pt-6 border-t border-gold/20">
            <div>
              <div className="font-serif text-3xl font-bold text-gold">
                <AnimatedNumber value={totalJudgments} />
              </div>
              <div className="text-xs text-muted mt-1">SC Judgments</div>
            </div>
            <div>
              <div className="font-serif text-3xl font-bold text-gold">
                <AnimatedNumber value={totalChunks} />
              </div>
              <div className="text-xs text-muted mt-1">Indexed Chunks</div>
            </div>
            <div>
              <div className="font-serif text-3xl font-bold text-gold">
                <AnimatedNumber value={rrAcc * 100} decimals={2} suffix="%" />
              </div>
              <div className="text-xs text-muted mt-1">Rhetorical Role Acc</div>
            </div>
            <div>
              <div className="font-serif text-3xl font-bold text-gold">
                <AnimatedNumber value={nerF1} decimals={4} />
              </div>
              <div className="text-xs text-muted mt-1">LegalNER Micro-F1</div>
            </div>
            <div className="col-span-2 md:col-span-1">
              <div className="font-serif text-3xl font-bold text-gold">
                <AnimatedNumber value={bestNdcg} decimals={4} />
              </div>
              <div className="text-xs text-muted mt-1">Best NLP NDCG@10</div>
            </div>
          </div>
        </div>
      </section>

      {/* CHAPTER 03 — FROM QUESTION TO PRECEDENT */}
      <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-16 sm:py-20 space-y-8">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="space-y-2 max-w-2xl">
            <span className="font-mono text-xs uppercase tracking-[0.22em] text-gold-dark">
              Chapter 03 · From Question to Precedent
            </span>
            <h2 className="font-serif text-3xl sm:text-4xl font-semibold text-obsidian">
              Interactive 7-Stage Pipeline Walkthrough
            </h2>
          </div>
          <span className="px-3 py-1 rounded-full bg-ivory-200 border border-obsidian/15 font-mono text-[11px] text-forest">
            Illustrative Walkthrough · Click any stage
          </span>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2">
          {PIPELINE_STAGES.map((st, idx) => (
            <button
              key={st.id}
              type="button"
              onClick={() => setActiveStage(idx)}
              className={`p-3 rounded-xl border text-left text-xs transition-all ${
                activeStage === idx
                  ? "bg-obsidian text-gold border-gold shadow-md"
                  : "bg-ivory-50 text-obsidian border-obsidian/15 hover:border-gold"
              }`}
            >
              <div className="font-semibold leading-snug">{st.title}</div>
            </button>
          ))}
        </div>

        <div className="editorial-panel p-6 grid grid-cols-1 md:grid-cols-3 gap-4 text-xs sm:text-sm">
          <div className="p-4 rounded-xl bg-ivory-100 border border-obsidian/10">
            <div className="font-mono text-[11px] uppercase text-forest/70 mb-1">Stage Input</div>
            <div className="font-mono text-obsidian">{PIPELINE_STAGES[activeStage].sampleIn}</div>
          </div>
          <div className="p-4 rounded-xl bg-ivory-100 border border-obsidian/10">
            <div className="font-mono text-[11px] uppercase text-forest/70 mb-1">Transformation Output</div>
            <div className="font-mono text-obsidian">{PIPELINE_STAGES[activeStage].sampleOut}</div>
          </div>
          <div className="p-4 rounded-xl bg-obsidian text-ivory-100 border border-gold/25">
            <div className="font-mono text-[11px] uppercase text-gold mb-1">Why It Matters</div>
            <div>{PIPELINE_STAGES[activeStage].note}</div>
          </div>
        </div>
      </section>

      {/* CHAPTER 04 — A CONNECTED LEGAL UNIVERSE */}
      <section className="border-t border-obsidian/15 bg-ivory-50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-16 space-y-6">
          <div className="space-y-2 max-w-2xl">
            <span className="font-mono text-xs uppercase tracking-[0.22em] text-gold-dark">
              Chapter 04 · A Connected Legal Universe
            </span>
            <h2 className="font-serif text-3xl sm:text-4xl font-semibold text-obsidian">
              Explore Supreme Court Citation Relationships
            </h2>
          </div>

          <CitationUniverse onOpenCaseInWorkspace={onOpenCaseInWorkspace} />
        </div>
      </section>

      {/* CHAPTER 05 — EXPERIENCE LAWLINGO */}
      <section className="bg-obsidian text-ivory-100 border-t border-gold/25">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-16 text-center space-y-6">
          <span className="font-mono text-xs uppercase tracking-[0.22em] text-gold">
            Chapter 05 · Experience LawLingo
          </span>
          <h2 className="font-serif text-3xl sm:text-5xl font-semibold text-ivory-50 max-w-3xl mx-auto">
            Begin a grounded precedent conversation.
          </h2>

          {samples.length > 0 && (
            <div className="flex flex-wrap justify-center gap-2.5 max-w-3xl mx-auto pt-2">
              {samples.slice(0, 4).map((s, i) => (
                <button
                  key={i}
                  type="button"
                  onClick={() => onLaunchQuery(s.query)}
                  className="px-4 py-2 rounded-full bg-forest hover:bg-gold hover:text-obsidian border border-gold/30 text-xs text-ivory-100 transition-colors"
                >
                  {s.title}
                </button>
              ))}
            </div>
          )}

          <div className="pt-2">
            <MagneticButton
              type="button"
              onClick={() => onNavigate("workspace")}
              className="inline-flex items-center gap-2 px-7 py-3.5 rounded-xl bg-gold hover:bg-gold-light text-obsidian font-semibold text-sm transition-colors"
            >
              <Sparkles className="w-4 h-4" />
              <span>{t("home.openWorkspace")}</span>
              <ArrowRight className="w-4 h-4" />
            </MagneticButton>
          </div>
        </div>

        <footer className="border-t border-gold/20 py-8 px-4 sm:px-6 lg:px-8 max-w-7xl mx-auto flex flex-col md:flex-row items-start md:items-center justify-between gap-4 text-xs text-muted">
          <p>{t("home.disclaimer")}</p>
          <div className="flex gap-4 text-ivory-200 font-medium shrink-0">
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
        </footer>
      </section>
    </div>
  );
}
