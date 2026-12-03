import React, { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts";
import {
  Database,
  Cpu,
  Layers,
  ArrowRight,
  CheckCircle2,
  AlertCircle,
  Search,
  FileText,
  Scale,
} from "lucide-react";
import { api } from "../api/client";
import { usePreferences } from "../context/PreferencesContext";
import { AnimatedNumber, LegalLoadingState, StaggerItem } from "../components/MotionPrimitives";

export default function OverviewPage({ onNavigate }) {
  const { t } = useTranslation();
  const { isSimple } = usePreferences();
  const [stats, setStats] = useState(null);
  const [models, setModels] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([api.getDatasetsStats(), api.getModelsMetadata()])
      .then(([ds, md]) => {
        setStats(ds);
        setModels(md?.models);
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return <LegalLoadingState message={t("common.loading")} />;
  }
  if (error) {
    return (
      <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-sm flex items-center gap-2">
        <AlertCircle className="w-4 h-4" />
        <span>
          {t("common.error")}: {error}
        </span>
      </div>
    );
  }

  const corpus = stats?.corpus || {};
  const verified = stats?.verified_training_datasets || {};
  const yearData = Object.entries(corpus.judgments_by_year || {}).map(([year, count]) => ({
    year,
    judgments: count,
  }));

  const nerF1 = models?.legal_ner?.evaluation?.test_evaluation?.overall_f1;
  const rrAcc = models?.rhetorical_roles?.evaluation?.test_evaluation?.accuracy;
  const rerankAuc = models?.precedent_reranker?.test_pairwise_metrics?.roc_auc;

  const nerTotal =
    (verified?.ner?.splits?.train?.records || 0) +
    (verified?.ner?.splits?.val?.records || 0) +
    (verified?.ner?.splits?.test?.records || 0);
  const rrTotal =
    (verified?.rhetorical_roles?.splits?.train?.records || 0) +
    (verified?.rhetorical_roles?.splits?.val?.records || 0) +
    (verified?.rhetorical_roles?.splits?.test?.records || 0);

  return (
    <div className="space-y-6">
      {/* Legal Hero Section */}
      <StaggerItem delay={0}>
        <section className="relative overflow-hidden rounded-2xl bg-navy-900 border border-brass-500/30 shadow-md">
          <div className="grid grid-cols-1 lg:grid-cols-12 items-center">
            <div className="lg:col-span-7 p-6 sm:p-8 space-y-4 z-10">
              <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-brass-500/15 border border-brass-400/40 text-brass-200 text-xs font-medium">
                <Scale className="w-3.5 h-3.5 text-brass-400" />
                <span>{t("overview.heroBadge")}</span>
              </div>
              <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-ivory-50 leading-snug">
                {t("overview.heroTitle")}
              </h2>
              <p className="text-sm sm:text-base text-navy-100/90 leading-relaxed max-w-2xl">
                {isSimple ? t("overview.heroDescSimple") : t("overview.heroDescTech")}
              </p>
              <div className="flex flex-wrap items-center gap-3 pt-1">
                <button
                  onClick={() => onNavigate("search")}
                  className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-brass-500 hover:bg-brass-400 text-navy-950 font-semibold text-sm transition-colors shadow-sm"
                >
                  <Search className="w-4 h-4" />
                  <span>{t("overview.ctaSearch")}</span>
                </button>
                <button
                  onClick={() => onNavigate("intelligence")}
                  className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-navy-800 hover:bg-navy-700 text-ivory-100 border border-brass-400/30 font-medium text-sm transition-colors"
                >
                  <FileText className="w-4 h-4 text-brass-400" />
                  <span>{t("overview.ctaIntelligence")}</span>
                </button>
              </div>
            </div>
            <div className="lg:col-span-5 h-48 sm:h-60 lg:h-full relative">
              <img
                src="/images/hero-courthouse.jpg"
                alt="Neoclassical Supreme Court Architecture"
                className="w-full h-full object-cover opacity-90"
              />
              <div className="absolute inset-0 bg-gradient-to-t lg:bg-gradient-to-r from-navy-900 via-navy-900/40 to-transparent" />
            </div>
          </div>
        </section>
      </StaggerItem>

      {/* KPI Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StaggerItem delay={0.05} className="legal-card-hover p-5">
          <div className="flex items-center justify-between text-xs text-navy-600 mb-1.5">
            <span>{t("overview.kpiJudgments")}</span>
            <Database className="w-4 h-4 text-brass-600" />
          </div>
          <div className="font-serif text-2xl font-bold text-navy-900">
            <AnimatedNumber value={corpus.total_judgments || 0} />
          </div>
          <div className="text-xs text-navy-600 mt-1">
            {(corpus.total_chunks || 0).toLocaleString()} {t("overview.kpiChunks").toLowerCase()}
          </div>
        </StaggerItem>

        <StaggerItem delay={0.1} className="legal-card-hover p-5">
          <div className="flex items-center justify-between text-xs text-navy-600 mb-1.5">
            <span>{t("overview.kpiNer")}</span>
            <Cpu className="w-4 h-4 text-teal-600" />
          </div>
          <div className="font-serif text-2xl font-bold text-navy-900">
            {nerF1 != null ? <AnimatedNumber value={nerF1 * 100} decimals={2} suffix="%" /> : "N/A"}
          </div>
          <div className="text-xs text-navy-600 mt-1">
            {nerTotal.toLocaleString()} LegalEval paragraphs
          </div>
        </StaggerItem>

        <StaggerItem delay={0.15} className="legal-card-hover p-5">
          <div className="flex items-center justify-between text-xs text-navy-600 mb-1.5">
            <span>{t("overview.kpiRr")}</span>
            <Layers className="w-4 h-4 text-teal-600" />
          </div>
          <div className="font-serif text-2xl font-bold text-navy-900">
            {rrAcc != null ? <AnimatedNumber value={rrAcc * 100} decimals={2} suffix="%" /> : "N/A"}
          </div>
          <div className="text-xs text-navy-600 mt-1">
            {rrTotal.toLocaleString()} LegalEval sentences
          </div>
        </StaggerItem>

        <StaggerItem delay={0.2} className="legal-card-hover p-5">
          <div className="flex items-center justify-between text-xs text-navy-600 mb-1.5">
            <span>{t("overview.kpiReranker")}</span>
            <CheckCircle2 className="w-4 h-4 text-brass-600" />
          </div>
          <div className="font-serif text-2xl font-bold text-navy-900">
            {rerankAuc != null ? <AnimatedNumber value={rerankAuc} decimals={4} /> : "N/A"}
          </div>
          <div className="text-xs text-navy-600 mt-1">
            Logistic Regression (query-disjoint)
          </div>
        </StaggerItem>
      </div>

      {/* Architecture + Corpus Year Chart */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 legal-card p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="font-serif text-base font-semibold text-navy-900">
              {t("overview.archTitle")}
            </h2>
            <button
              onClick={() => onNavigate("search")}
              className="text-xs font-semibold text-brass-700 hover:text-brass-600 inline-flex items-center gap-1"
            >
              <span>{t("overview.ctaSearch")}</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs sm:text-sm">
            <div className="p-4 rounded-xl bg-ivory-100/80 border border-ivory-300 space-y-2">
              <div className="font-semibold text-navy-900 flex items-center justify-between gap-2">
                <span>{t("overview.nlpPipeTitle")}</span>
                <span className="px-2 py-0.5 rounded bg-teal-50 text-teal-800 border border-teal-200 font-mono text-[10px] shrink-0">
                  ~224 ms
                </span>
              </div>
              <p className="text-xs text-navy-700 leading-relaxed">
                {isSimple ? t("overview.nlpPipeSimple") : t("overview.nlpPipeTech")}
              </p>
            </div>

            <div className="p-4 rounded-xl bg-navy-50/70 border border-navy-200 space-y-2">
              <div className="font-semibold text-navy-900 flex items-center justify-between gap-2">
                <span>{t("overview.llmPipeTitle")}</span>
                <span className="px-2 py-0.5 rounded bg-brass-100 text-brass-700 border border-brass-200 font-mono text-[10px] shrink-0">
                  Gemini 3 Flash
                </span>
              </div>
              <p className="text-xs text-navy-700 leading-relaxed">
                {isSimple ? t("overview.llmPipeSimple") : t("overview.llmPipeTech")}
              </p>
            </div>
          </div>
        </div>

        <div className="legal-card p-6">
          <h2 className="font-serif text-base font-semibold text-navy-900 mb-1">
            {t("overview.yearChartTitle")}
          </h2>
          <p className="text-xs text-navy-500 mb-4">Supreme Court of India (INSC)</p>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={yearData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e8dec9" />
                <XAxis dataKey="year" tick={{ fontSize: 12, fill: "#334e68" }} />
                <YAxis tick={{ fontSize: 12, fill: "#334e68" }} />
                <Tooltip />
                <Bar dataKey="judgments" fill="#102A43" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Verified Dataset Splits Table */}
      <div className="legal-card p-6">
        <h2 className="font-serif text-base font-semibold text-navy-900 mb-3">
          {t("overview.splitsTitle")}
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full text-xs sm:text-sm text-left">
            <thead className="bg-ivory-100 text-navy-700 border-b border-ivory-300">
              <tr>
                <th className="py-2.5 px-3 font-semibold">Task</th>
                <th className="py-2.5 px-3 font-semibold">Provenance</th>
                <th className="py-2.5 px-3 font-semibold">Train</th>
                <th className="py-2.5 px-3 font-semibold">Validation</th>
                <th className="py-2.5 px-3 font-semibold">Held-Out Test</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-ivory-200 text-navy-800">
              <tr>
                <td className="py-2.5 px-3 font-medium text-navy-900">LegalNER (8 Classes)</td>
                <td className="py-2.5 px-3">SemEval 2023 Task 6B / OpenNyAI</td>
                <td className="py-2.5 px-3 font-mono">{verified?.ner?.splits?.train?.records?.toLocaleString()}</td>
                <td className="py-2.5 px-3 font-mono">{verified?.ner?.splits?.val?.records?.toLocaleString()}</td>
                <td className="py-2.5 px-3 font-mono">{verified?.ner?.splits?.test?.records?.toLocaleString()}</td>
              </tr>
              <tr>
                <td className="py-2.5 px-3 font-medium text-navy-900">Rhetorical Roles</td>
                <td className="py-2.5 px-3">SemEval 2023 Task 6A / OpenNyAI</td>
                <td className="py-2.5 px-3 font-mono">{verified?.rhetorical_roles?.splits?.train?.records?.toLocaleString()}</td>
                <td className="py-2.5 px-3 font-mono">{verified?.rhetorical_roles?.splits?.val?.records?.toLocaleString()}</td>
                <td className="py-2.5 px-3 font-mono">{verified?.rhetorical_roles?.splits?.test?.records?.toLocaleString()}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
