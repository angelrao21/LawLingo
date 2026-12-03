import React, { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  Search,
  Upload,
  Calendar,
  Loader2,
  AlertCircle,
  BookOpen,
  Scale,
  CheckCircle2,
  Languages,
} from "lucide-react";
import { api } from "../api/client";
import { ExecutionModeBadge, ROLE_COLORS } from "../components/StatusBadge";
import { usePreferences } from "../context/PreferencesContext";
import { LegalLoadingState, ModeExplainer } from "../components/MotionPrimitives";

const NLP_METHODS = [
  { id: "rr_entity_hybrid", label: "RR + Entity Hybrid (Proposed Innovation)" },
  { id: "supervised_reranker", label: "Supervised LR Reranker" },
  { id: "rrf", label: "BM25 + SBERT + RRF" },
  { id: "sbert", label: "Pretrained SBERT" },
  { id: "bm25", label: "BM25 (legal_tokenize)" },
  { id: "tfidf", label: "TF-IDF Baseline" },
  { id: "bow", label: "Bag-of-Words Baseline" },
];

const MULTILINGUAL_SAMPLES = {
  hi: [
    {
      title: "धारा 482 CrPC रद्द करना",
      query: "उच्चतम न्यायालय धारा 482 CrPC याचिका रद्द करना",
    },
    {
      title: "अग्रिम जमानत / NDPS",
      query: "NDPS अधिनियम जमानत याचिका अनुच्छेद 21",
    },
  ],
  es: [
    {
      title: "Anulación Sección 482 CrPC",
      query: "Corte Suprema petición anulación Sección 482 CrPC",
    },
    {
      title: "Libertad bajo fianza / Artículo 21",
      query: "libertad bajo fianza Artículo 21 Constitución derechos fundamentales",
    },
  ],
};

export default function PrecedentSearchPage({ onOpenCase }) {
  const { t } = useTranslation();
  const { isSimple, language } = usePreferences();

  const [query, setQuery] = useState(
    "Section 302 IPC murder conviction circumstantial evidence last seen theory"
  );
  const [searchMode, setSearchMode] = useState("nlp"); // 'nlp' | 'llm' | 'compare'
  const [nlpMethod, setNlpMethod] = useState("rr_entity_hybrid");
  const [topK, setTopK] = useState(5);
  const [queryDate, setQueryDate] = useState("");
  const [forceFallback, setForceFallback] = useState(false);

  const [samples, setSamples] = useState([]);
  const [loading, setLoading] = useState(false);
  const [jobProgress, setJobProgress] = useState(null);
  const [error, setError] = useState(null);

  const [nlpRes, setNlpRes] = useState(null);
  const [llmRes, setLlmRes] = useState(null);
  const [compareRes, setCompareRes] = useState(null);
  const [translationMeta, setTranslationMeta] = useState(null);

  useEffect(() => {
    api.getSampleQueries().then(setSamples).catch(() => {});
  }, []);

  const handlePdfUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const analyzed = await api.analyzePdf(file, 3);
      const summaryText = (analyzed.extractive_summary || []).map((s) => s.sentence).join(" ");
      const issuesText = (analyzed.legal_issues || []).join(" ");
      const extractedQuery = (issuesText || summaryText || analyzed.pages?.[0]?.text || "").slice(0, 900);
      if (extractedQuery) {
        setQuery(extractedQuery);
      }
    } catch (err) {
      setError(`PDF extraction failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const runSearch = async (e) => {
    if (e) e.preventDefault();
    if (!query.trim() || query.trim().length < 2) {
      setError(t("search.emptyError"));
      return;
    }
    setLoading(true);
    setError(null);
    setJobProgress(null);
    setTranslationMeta(null);

    try {
      if (searchMode === "nlp") {
        setLlmRes(null);
        setCompareRes(null);
        const res = await api.nlpSearch({
          query: query.trim(),
          method: nlpMethod,
          top_k: Number(topK),
          query_date: queryDate || null,
          source_lang: language,
        });
        setNlpRes(res);
        if (res.translation_used) setTranslationMeta(res);
      } else if (searchMode === "llm") {
        setNlpRes(null);
        setCompareRes(null);
        const job = await api.submitLLMJob({
          query: query.trim(),
          top_k: Number(topK),
          query_date: queryDate || null,
          force_fallback: forceFallback,
          source_lang: language,
        });
        if (job.translation_used) setTranslationMeta(job);
        setJobProgress({ status: "queued", pct: 15, stage: "Starting 3-stage LLM pipeline..." });
        let finalJob = null;
        for (let i = 0; i < 60; i++) {
          await new Promise((r) => setTimeout(r, 1000));
          const poll = await api.getLLMJob(job.job_id);
          setJobProgress({
            status: poll.status,
            pct: poll.progress_pct,
            stage: poll.stage,
          });
          if (poll.status === "completed") {
            finalJob = poll.result;
            break;
          }
          if (poll.status === "failed") {
            throw new Error(poll.error || "Async LLM job failed");
          }
        }
        if (!finalJob) throw new Error("LLM job timed out waiting for completion.");
        setLlmRes(finalJob);
      } else {
        setNlpRes(null);
        setLlmRes(null);
        const res = await api.compareSearch({
          query: query.trim(),
          nlp_method: nlpMethod,
          top_k: Number(topK),
          query_date: queryDate || null,
          force_fallback: forceFallback,
          source_lang: language,
        });
        setCompareRes(res);
        if (res.translation_used) setTranslationMeta(res);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const renderJudgmentCard = (item, idx, isLLM = false) => (
    <div key={item.document_key || idx} className="legal-card-hover p-4 sm:p-5 space-y-2.5">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="space-y-0.5 min-w-0">
          <div className="flex items-center gap-2">
            <span className="px-2 py-0.5 rounded bg-navy-900 text-brass-200 font-mono text-[11px] font-semibold">
              #{item.rank || idx + 1}
            </span>
            <h3 className="font-serif text-sm sm:text-base font-semibold text-navy-900 truncate">
              {item.case_name || item.document_key}
            </h3>
          </div>
          <div className="text-xs text-navy-600 font-mono flex flex-wrap gap-3">
            <span>{item.document_key}</span>
            {item.citation && <span>{item.citation}</span>}
            {item.decision_date && <span>Date: {item.decision_date}</span>}
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {item.rhetorical_role && (
            <span
              className={`px-2 py-0.5 rounded-full border text-[11px] font-medium ${
                ROLE_COLORS[item.rhetorical_role] || ROLE_COLORS.PROCEDURAL
              }`}
            >
              {item.rhetorical_role}
            </span>
          )}
          <span className="px-2.5 py-0.5 rounded-full bg-teal-50 text-teal-800 border border-teal-200 font-mono text-xs">
            Score: {Number(isLLM ? item.relevance_score : item.score || 0).toFixed(4)}
          </span>
        </div>
      </div>

      {isLLM && item.relevance_reasoning && (
        <div className="p-3 rounded-lg bg-navy-50/70 border border-navy-100 text-xs text-navy-800">
          <span className="font-semibold">LLM Reasoning: </span>
          {item.relevance_reasoning}
        </div>
      )}

      {(item.supporting_passages?.[0]?.excerpt || item.snippet) && (
        <div className="space-y-1">
          <div className="text-[10px] font-mono uppercase tracking-wider text-navy-500">
            {t("search.authoritativeNotice")}
          </div>
          <p className="text-xs sm:text-sm text-navy-800 leading-relaxed bg-ivory-100/70 p-3 rounded-lg border border-ivory-200">
            “{item.supporting_passages?.[0]?.excerpt || item.snippet}”
            {item.supporting_passages?.[0]?.page_start && (
              <span className="ml-2 font-mono text-[11px] text-navy-500">
                (Pages {item.supporting_passages[0].page_start}–{item.supporting_passages[0].page_end})
              </span>
            )}
          </p>
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-xs">
        <div className="flex flex-wrap gap-1.5">
          {(item.matched_statutes || []).slice(0, 4).map((st, i) => (
            <span
              key={i}
              className="px-2 py-0.5 rounded bg-brass-50 text-brass-700 border border-brass-200 font-mono text-[11px]"
            >
              {st}
            </span>
          ))}
          {(item.verified_citations || []).slice(0, 2).map((cit, i) => (
            <span
              key={`c-${i}`}
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200 font-mono text-[11px]"
            >
              <CheckCircle2 className="w-3 h-3" />
              {cit}
            </span>
          ))}
        </div>

        {onOpenCase && (
          <button
            onClick={() => onOpenCase(item.document_key)}
            className="text-xs font-semibold text-brass-700 hover:text-brass-600 inline-flex items-center gap-1"
          >
            <BookOpen className="w-3.5 h-3.5" />
            <span>{t("search.openCase")}</span>
          </button>
        )}
      </div>
    </div>
  );

  const activeSamples =
    language !== "en" && MULTILINGUAL_SAMPLES[language]
      ? [...MULTILINGUAL_SAMPLES[language], ...samples.slice(0, 2)]
      : samples;

  return (
    <div className="space-y-5">
      <ModeExplainer
        simpleText={t("search.simpleExplainer")}
        technicalText={t("search.techExplainer")}
      />

      {/* Control Panel */}
      <form onSubmit={runSearch} className="legal-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="inline-flex flex-wrap rounded-lg bg-ivory-200/80 border border-ivory-300 p-1">
            {[
              { id: "nlp", label: t("search.modeNlp") },
              { id: "llm", label: t("search.modeLlm") },
              { id: "compare", label: t("search.modeCompare") },
            ].map((tab) => (
              <button
                type="button"
                key={tab.id}
                onClick={() => setSearchMode(tab.id)}
                className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${
                  searchMode === tab.id
                    ? "bg-navy-900 text-brass-200 shadow-sm"
                    : "text-navy-700 hover:text-navy-900"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          <label className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg border border-ivory-300 bg-ivory-50 text-xs font-medium text-navy-800 hover:bg-ivory-100 cursor-pointer">
            <Upload className="w-3.5 h-3.5 text-brass-600" />
            <span>{t("search.uploadPdfQuery")}</span>
            <input type="file" accept=".pdf" onChange={handlePdfUpload} className="hidden" />
          </label>
        </div>

        <textarea
          rows={3}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={t("search.placeholder")}
          className="w-full rounded-lg border border-ivory-300 bg-ivory-50/50 px-3.5 py-2.5 text-sm text-navy-900 focus:outline-none focus:ring-2 focus:ring-brass-400/50 focus:border-brass-500"
        />

        <div className="flex flex-wrap items-center gap-3 text-xs">
          {(searchMode === "nlp" || searchMode === "compare") && (
            <div className="flex items-center gap-2">
              <span className="text-navy-600 font-medium">{t("search.methodLabel")}:</span>
              <select
                value={nlpMethod}
                onChange={(e) => setNlpMethod(e.target.value)}
                className="rounded-lg border border-ivory-300 px-2.5 py-1.5 bg-white text-navy-900"
              >
                {NLP_METHODS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="flex items-center gap-2">
            <span className="text-navy-600 font-medium">{t("search.topK")}:</span>
            <select
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="rounded-lg border border-ivory-300 px-2.5 py-1.5 bg-white text-navy-900"
            >
              {[3, 5, 10, 15].map((k) => (
                <option key={k} value={k}>
                  {k}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-2">
            <Calendar className="w-3.5 h-3.5 text-brass-600" />
            <span className="text-navy-600 font-medium">{t("search.dateFilter")}:</span>
            <input
              type="date"
              value={queryDate}
              onChange={(e) => setQueryDate(e.target.value)}
              className="rounded-lg border border-ivory-300 px-2.5 py-1 bg-white text-navy-900"
            />
          </div>

          {(searchMode === "llm" || searchMode === "compare") && (
            <label className="inline-flex items-center gap-1.5 text-navy-700 cursor-pointer">
              <input
                type="checkbox"
                checked={forceFallback}
                onChange={(e) => setForceFallback(e.target.checked)}
                className="rounded border-ivory-300 text-navy-900"
              />
              <span>Force Offline Fallback</span>
            </label>
          )}

          <button
            type="submit"
            disabled={loading}
            className="ml-auto inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-navy-900 hover:bg-navy-800 text-brass-200 font-semibold text-xs transition-colors disabled:opacity-60"
          >
            {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Search className="w-3.5 h-3.5" />}
            <span>{loading ? t("common.loading") : t("search.runBtn")}</span>
          </button>
        </div>

        {activeSamples.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5 pt-2 border-t border-ivory-200">
            <span className="text-[11px] text-navy-500 mr-1">{t("search.sampleQueries")}</span>
            {activeSamples.map((s, i) => (
              <button
                type="button"
                key={i}
                onClick={() => setQuery(s.query)}
                className="px-2.5 py-1 rounded-full bg-ivory-100 hover:bg-brass-100 hover:text-navy-900 border border-ivory-300 text-[11px] text-navy-700 transition-colors"
              >
                {s.title}
              </button>
            ))}
          </div>
        )}
      </form>

      {/* Multilingual Translation Transparency Banner */}
      {translationMeta && translationMeta.translation_used && (
        <div className="legal-card border-brass-300 bg-brass-50/70 p-4 space-y-2 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-semibold text-navy-900 inline-flex items-center gap-1.5">
              <Languages className="w-4 h-4 text-brass-700" />
              {t("search.translationBanner")}
            </span>
            <span className="px-2 py-0.5 rounded bg-white border border-brass-200 font-mono text-[11px] text-navy-700">
              {translationMeta.translation_mode}
            </span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
            <div className="p-2 rounded bg-white border border-ivory-300">
              <span className="text-[10px] uppercase text-navy-500 block">{t("search.originalQuery")}</span>
              <span className="text-navy-900 font-medium">{translationMeta.original_query}</span>
            </div>
            <div className="p-2 rounded bg-white border border-ivory-300">
              <span className="text-[10px] uppercase text-navy-500 block">{t("search.translatedQuery")}</span>
              <span className="text-navy-900 font-mono">{translationMeta.translated_query}</span>
            </div>
          </div>
          <p className="text-[11px] text-navy-600">{translationMeta.translation_disclaimer || t("search.translationNote")}</p>
        </div>
      )}

      {loading && !jobProgress && <LegalLoadingState message={t("search.loading")} />}

      {/* Async LLM Progress */}
      {jobProgress && loading && (
        <div className="legal-card border-brass-300 p-4 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-navy-900">LLM Pipeline Stage: {jobProgress.stage}</span>
            <span className="font-mono text-brass-700">{jobProgress.pct}%</span>
          </div>
          <div className="w-full h-2 bg-ivory-200 rounded-full overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-navy-800 to-brass-500 transition-all duration-300"
              style={{ width: `${jobProgress.pct}%` }}
            />
          </div>
        </div>
      )}

      {error && (
        <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* NLP Only Results */}
      {nlpRes && (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between text-xs text-navy-600 px-1">
            <span>
              Method: <strong className="text-navy-900 font-mono">{nlpRes.method}</strong> •{" "}
              {nlpRes.total_results} unique judgments • {nlpRes.latency_ms} {t("common.ms")}
              {nlpRes.cached ? " (cached)" : ""}
            </span>
            <span className="px-2 py-0.5 rounded bg-teal-50 text-teal-800 border border-teal-200 font-mono">
              LLM-Free
            </span>
          </div>
          {nlpRes.results.map((r, i) => renderJudgmentCard(r, i, false))}
        </div>
      )}

      {/* LLM Only Results */}
      {llmRes && (
        <div className="space-y-3">
          <div className="legal-card p-4 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2">
              <ExecutionModeBadge mode={llmRes.execution_mode} />
              <span className="font-mono text-navy-700">
                {llmRes.provider} / {llmRes.model}
              </span>
              <span className="text-navy-500">
                • {llmRes.telemetry?.total_latency_ms} {t("common.ms")} •{" "}
                {llmRes.telemetry?.token_usage?.total_tokens || 0} tokens
              </span>
            </div>
            {llmRes.fallback_reason && (
              <span className="text-amber-700">Note: {llmRes.fallback_reason}</span>
            )}
          </div>
          {(llmRes.precedents || []).map((r, i) => renderJudgmentCard(r, i, true))}
        </div>
      )}

      {/* Side-by-Side Comparison */}
      {compareRes && (
        <div className="space-y-4">
          <div className="legal-card p-4 flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex items-center gap-2">
              <Scale className="w-4 h-4 text-brass-600" />
              <span className="font-semibold text-navy-900">{t("search.modeCompare")}</span>
              <ExecutionModeBadge mode={compareRes.llm?.execution_mode} />
            </div>
            <div className="flex flex-wrap gap-4 font-mono text-navy-700">
              <span>NLP: {compareRes.nlp?.latency_ms} {t("common.ms")}</span>
              <span>LLM: {compareRes.llm?.telemetry?.total_latency_ms} {t("common.ms")}</span>
              <span>
                Jaccard Overlap: {(compareRes.comparison?.jaccard_overlap * 100).toFixed(1)}% (
                {compareRes.comparison?.shared_document_keys?.length || 0} shared)
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="space-y-3">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-navy-900 px-1">
                Method A: NLP ({compareRes.nlp?.method})
              </h3>
              {(compareRes.nlp?.results || []).map((r, i) => renderJudgmentCard(r, i, false))}
            </div>
            <div className="space-y-3">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-navy-900 px-1">
                Method B: LLM ({compareRes.llm?.model})
              </h3>
              {(compareRes.llm?.results || []).map((r, i) => renderJudgmentCard(r, i, true))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
