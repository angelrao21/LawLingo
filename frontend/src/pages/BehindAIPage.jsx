import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import { ChevronDown, Cpu, FlaskConical, Layers, BarChart3, Swords } from "lucide-react";
import { usePreferences } from "../context/PreferencesContext";
import NLPLaboratoryPage from "./NLPLaboratoryPage";
import ModelTrainingPage from "./ModelTrainingPage";
import ResearchEvaluationPage from "./ResearchEvaluationPage";
import NLPVersusLLMArena from "../components/NLPVersusLLMArena";

export default function BehindAIPage() {
  const { t } = useTranslation();
  const { isSimple } = usePreferences();
  const [activeTab, setActiveTab] = useState("lab"); // arch | lab | training | arena | research
  const [showMethodNote, setShowMethodNote] = useState(false);

  const tabs = [
    { id: "arch", label: t("behind.tabArch"), icon: Layers },
    { id: "lab", label: t("behind.tabLab"), icon: FlaskConical },
    { id: "training", label: t("behind.tabTraining"), icon: Cpu },
    { id: "arena", label: "NLP vs. LLM Arena", icon: Swords },
    { id: "research", label: t("behind.tabResearch"), icon: BarChart3 },
  ];

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6">
      <div className="editorial-panel p-6 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1 max-w-3xl">
            <h1 className="font-serif text-2xl sm:text-3xl font-semibold text-obsidian">
              {t("behind.title")}
            </h1>
            <p className="text-sm text-forest/80 leading-relaxed">
              {isSimple ? t("behind.subSimple") : t("behind.subTech")}
            </p>
          </div>
          <button
            type="button"
            onClick={() => setShowMethodNote((s) => !s)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-obsidian/20 bg-ivory-100 text-xs font-medium text-obsidian hover:border-gold"
          >
            <span>Experiment Reproducibility</span>
            <ChevronDown className={`w-3.5 h-3.5 transition-transform ${showMethodNote ? "rotate-180" : ""}`} />
          </button>
        </div>

        {showMethodNote && (
          <div className="p-4 rounded-xl bg-ivory-100 border border-obsidian/15 text-xs text-forest space-y-1.5">
            <p>
              <strong>Local Backbone Disclosure:</strong> Local NER and Rhetorical Role transformers use{" "}
              <code>sentence-transformers/all-MiniLM-L6-v2</code> (22M params, CPU); a Colab GPU notebook (
              <code>notebooks/train_inlegalbert_colab.ipynb</code>) is provided for 110M <code>law-ai/InLegalBERT</code>.
            </p>
            <p>
              <strong>Split Isolation:</strong> LegalNER (8,041/1,394/949) and Rhetorical Roles (25,418/3,568/2,890)
              are split at document level; Precedent Retrieval (30/10/10 queries) is split strictly by <code>query_id</code>.
            </p>
          </div>
        )}

        <div className="flex flex-wrap gap-2 pt-2 border-t border-obsidian/10">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                data-testid={`behind-tab-${tab.id}`}
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-medium transition-colors ${
                  active
                    ? "bg-obsidian text-gold"
                    : "bg-ivory-100 text-obsidian border border-obsidian/15 hover:border-gold"
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>
      </div>

      {activeTab === "arch" && (
        <div className="editorial-panel p-6 space-y-6">
          <h2 className="font-serif text-xl font-semibold text-obsidian">
            Dual-Pipeline Architecture (Independent NLP vs. 3-Stage Gemini)
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6 text-sm">
            <div className="p-5 rounded-xl bg-ivory-100 border border-obsidian/15 space-y-3">
              <div className="font-mono text-xs uppercase tracking-wider text-gold-dark">
                Pipeline A · LLM-Free NLP Engine
              </div>
              <ol className="space-y-2 text-xs sm:text-sm text-obsidian list-decimal list-inside">
                <li>PyMuPDF page extraction &amp; <code>legal_tokenize()</code> statutory normalization</li>
                <li>7 retrievers: BoW, TF-IDF, BM25, 384-d SBERT, RRF (k=60), Supervised Reranker v2</li>
                <li>Phase 7 Rhetorical-Role Weighted Hybrid (<code>ISSUES 1.35, REASONING 1.30</code>)</li>
                <li>Temporal cutoff (<code>decision_date ≤ query_date</code>) &amp; citation matching</li>
              </ol>
            </div>
            <div className="p-5 rounded-xl bg-obsidian text-ivory-100 border border-gold/30 space-y-3">
              <div className="font-mono text-xs uppercase tracking-wider text-gold">
                Pipeline B · Independent 3-Stage Gemini
              </div>
              <ol className="space-y-2 text-xs sm:text-sm text-ivory-200 list-decimal list-inside">
                <li>Stage 1: Structured legal facts, issues &amp; search query extraction</li>
                <li>Stage 2: Independent corpus discovery + <code>CorpusValidator</code> (1.0000 validity)</li>
                <li>Stage 3: LLM relevance scoring (0–10) &amp; explicit reasoning</li>
                <li>Mode separation: <code>live_llm</code> vs. <code>offline_fallback</code> on quota limit</li>
              </ol>
            </div>
          </div>
        </div>
      )}

      {activeTab === "lab" && <NLPLaboratoryPage />}
      {activeTab === "training" && <ModelTrainingPage />}
      {activeTab === "arena" && <NLPVersusLLMArena />}
      {activeTab === "research" && <ResearchEvaluationPage />}
    </div>
  );
}
