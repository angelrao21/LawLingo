import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import { Upload, FileText, Loader2, AlertCircle, CheckCircle2, Link2, Languages } from "lucide-react";
import { api } from "../api/client";
import { ENTITY_COLORS, ROLE_COLORS } from "../components/StatusBadge";
import { usePreferences } from "../context/PreferencesContext";
import { LegalLoadingState, ModeExplainer } from "../components/MotionPrimitives";

const SAMPLE_CASE_TEXT = `IN THE SUPREME COURT OF INDIA
Criminal Appeal No. 1420 of 2023.
Appellant Rajesh Kumar was convicted under Section 302 of the Indian Penal Code by the High Court of Delhi on 14 August 2022.
Whether circumstantial evidence alone, without a complete chain of events under Section 106 of the Indian Evidence Act, can sustain a conviction under Section 302 IPC?
Counsel for the appellant argued that the prosecution failed to establish motive and relied upon 2023 INSC 1004.
Held, the chain of circumstances must be complete and consistent only with the hypothesis of guilt. The appeal is allowed and the conviction is set aside.`;

export default function DocumentIntelligencePage() {
  const { t } = useTranslation();
  const { language } = usePreferences();

  const [textInput, setTextInput] = useState(SAMPLE_CASE_TEXT);
  const [result, setResult] = useState(null);
  const [activePageIdx, setActivePageIdx] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const [translatedSummary, setTranslatedSummary] = useState(null);
  const [translating, setTranslating] = useState(false);

  const handleAnalyzeText = async () => {
    if (!textInput.trim()) return;
    setLoading(true);
    setError(null);
    setTranslatedSummary(null);
    try {
      const data = await api.analyzeText({ text: textInput.trim(), document_id: "pasted_case" });
      setResult(data);
      setActivePageIdx(0);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handlePdfUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoading(true);
    setError(null);
    setTranslatedSummary(null);
    try {
      const data = await api.analyzePdf(file, 5);
      setResult(data);
      setActivePageIdx(0);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleSamplePdf = async (docKey) => {
    setLoading(true);
    setError(null);
    setTranslatedSummary(null);
    try {
      const data = await api.analyzeSamplePdf(docKey);
      setResult(data);
      setActivePageIdx(0);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleTranslateSummary = async (targetLang) => {
    if (!result?.extractive_summary?.length) return;
    setTranslating(true);
    try {
      const joined = result.extractive_summary.map((s) => s.sentence).join(" ");
      const res = await api.translateText({
        text: joined,
        target_lang: targetLang,
        source_lang: "en",
      });
      setTranslatedSummary(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setTranslating(false);
    }
  };

  return (
    <div className="space-y-5">
      <ModeExplainer
        simpleText={t("intelligence.simpleExplainer")}
        technicalText={t("intelligence.techExplainer")}
      />

      <div className="legal-card overflow-hidden">
        <div className="grid grid-cols-1 lg:grid-cols-12">
          <div className="lg:col-span-9 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-serif text-base font-semibold text-navy-900">
                  {t("intelligence.title")}
                </h2>
                <p className="text-xs text-navy-600">
                  PyMuPDF · LegalNER (8 classes) · Rhetorical Roles (7 classes) · Citations
                </p>
              </div>
              <label className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-navy-900 hover:bg-navy-800 text-brass-200 text-xs font-semibold cursor-pointer transition-colors">
                <Upload className="w-3.5 h-3.5 text-brass-400" />
                <span>{t("intelligence.uploadBtn")}</span>
                <input type="file" accept=".pdf" onChange={handlePdfUpload} className="hidden" />
              </label>
            </div>

            <textarea
              rows={5}
              value={textInput}
              onChange={(e) => setTextInput(e.target.value)}
              className="w-full rounded-lg border border-ivory-300 bg-ivory-50/50 px-3.5 py-2.5 text-xs font-mono text-navy-900 focus:outline-none focus:ring-2 focus:ring-brass-400/50"
            />

            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="text-navy-500">{t("intelligence.demoLabel")}</span>
                {["2023_INSC_1004", "2023_INSC_1008"].map((dk) => (
                  <button
                    key={dk}
                    type="button"
                    disabled={loading}
                    onClick={() => handleSamplePdf(dk)}
                    className="px-2.5 py-1 rounded-md bg-ivory-100 hover:bg-brass-100 hover:text-navy-900 border border-ivory-300 font-mono text-[11px] text-navy-700 transition-colors"
                  >
                    {dk}.pdf
                  </button>
                ))}
              </div>
              <button
                onClick={handleAnalyzeText}
                disabled={loading}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-teal-700 hover:bg-teal-800 text-white text-xs font-semibold disabled:opacity-60 transition-colors"
              >
                {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FileText className="w-3.5 h-3.5" />}
                <span>{t("intelligence.analyzeTextBtn")}</span>
              </button>
            </div>
          </div>

          <div className="hidden lg:block lg:col-span-3 relative bg-navy-900">
            <img
              src="/images/legal-library.jpg"
              alt="Law Books and Gavel"
              className="w-full h-full object-cover opacity-85"
            />
            <div className="absolute inset-0 bg-gradient-to-r from-navy-900/50 to-transparent" />
          </div>
        </div>
      </div>

      {loading && <LegalLoadingState message={t("intelligence.loading")} />}

      {error && (
        <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {result && !loading && (
        <div className="space-y-5">
          {/* Summary + Statutes + Citations */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            <div className="lg:col-span-2 legal-card p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="font-serif text-base font-semibold text-navy-900">
                    {t("intelligence.summaryTitle")}
                  </h3>
                  <span className="text-[11px] font-mono text-navy-500">
                    {result.total_words} words • {result.analysis_latency_ms} {t("common.ms")}
                  </span>
                </div>

                <div className="flex items-center gap-1.5 text-xs">
                  {["hi", "es"].map((tl) => (
                    <button
                      key={tl}
                      type="button"
                      disabled={translating}
                      onClick={() => handleTranslateSummary(tl)}
                      className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md border text-[11px] font-medium transition-colors ${
                        translatedSummary?.target_lang === tl
                          ? "bg-navy-900 text-brass-200 border-navy-900"
                          : "bg-ivory-100 text-navy-800 border-ivory-300 hover:bg-brass-100"
                      }`}
                    >
                      <Languages className="w-3 h-3" />
                      <span>{tl === "hi" ? "हिन्दी" : "Español"}</span>
                    </button>
                  ))}
                  {translatedSummary && (
                    <button
                      type="button"
                      onClick={() => setTranslatedSummary(null)}
                      className="px-2 py-1 rounded-md border border-ivory-300 text-[11px] text-navy-600 hover:bg-ivory-100"
                    >
                      {t("intelligence.showOriginal")}
                    </button>
                  )}
                </div>
              </div>

              {translatedSummary && (
                <div className="p-3.5 rounded-lg bg-brass-50/80 border border-brass-200 space-y-1.5 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-navy-900">
                      {t("intelligence.translateSummary")} ({translatedSummary.target_lang.toUpperCase()})
                    </span>
                    <span className="font-mono text-[10px] text-navy-600">
                      {translatedSummary.translation_mode}
                    </span>
                  </div>
                  <p className="text-navy-900 leading-relaxed">{translatedSummary.translated_text}</p>
                  <p className="text-[11px] text-navy-600">{t("intelligence.translationDisclaimer")}</p>
                </div>
              )}

              <div className="space-y-2">
                {(result.extractive_summary || []).map((s, idx) => (
                  <div key={idx} className="p-3 rounded-lg bg-ivory-100/70 border border-ivory-200 text-xs space-y-1">
                    <div className="flex items-center gap-2">
                      <span
                        className={`px-2 py-0.5 rounded-full border text-[10px] font-medium ${
                          ROLE_COLORS[s.rhetorical_role] || ROLE_COLORS.PROCEDURAL
                        }`}
                      >
                        {s.rhetorical_role}
                      </span>
                      {s.page_number && (
                        <span className="font-mono text-[10px] text-navy-500">Page {s.page_number}</span>
                      )}
                      <span className="ml-auto font-mono text-[10px] text-navy-400">
                        {t("common.authoritative")}
                      </span>
                    </div>
                    <p className="text-navy-800 leading-relaxed">{s.sentence}</p>
                  </div>
                ))}
              </div>
            </div>

            <div className="legal-card p-5 space-y-4">
              <div>
                <h3 className="font-serif text-base font-semibold text-navy-900 mb-2">
                  Statutes &amp; Sections
                </h3>
                <div className="flex flex-wrap gap-1.5">
                  {[...(result.statutes || []), ...(result.sections || [])].map((st, i) => (
                    <span
                      key={i}
                      className="px-2 py-0.5 rounded bg-brass-50 text-brass-700 border border-brass-200 font-mono text-[11px]"
                    >
                      {st}
                    </span>
                  ))}
                  {!result.statutes?.length && !result.sections?.length && (
                    <span className="text-xs text-navy-400">None detected</span>
                  )}
                </div>
              </div>

              <div>
                <h3 className="font-serif text-base font-semibold text-navy-900 mb-2">
                  {t("intelligence.citationsTitle")} ({result.citations?.total_citations || 0})
                </h3>
                <div className="space-y-1.5 max-h-40 overflow-y-auto">
                  {(result.citations?.resolved_intra_corpus || []).map((c, i) => (
                    <div
                      key={i}
                      className="flex items-center gap-1.5 text-xs text-emerald-700 bg-emerald-50 border border-emerald-200 rounded px-2 py-1 font-mono"
                    >
                      <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                      <span className="truncate">{c.target_document_key || c.raw_text}</span>
                    </div>
                  ))}
                  {(result.citations?.external_precedents || []).slice(0, 6).map((c, i) => (
                    <div
                      key={`ext-${i}`}
                      className="text-xs text-navy-700 bg-ivory-100 border border-ivory-200 rounded px-2 py-1 font-mono truncate"
                    >
                      {c.raw_text || c.normalized_text}
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* PDF Page Viewer */}
          {result.pages && result.pages.length > 0 && (
            <div className="legal-card p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="font-serif text-base font-semibold text-navy-900">
                  {t("intelligence.pagesTitle")} ({result.total_pages} pages)
                </h3>
                <div className="flex flex-wrap items-center gap-1.5">
                  {result.pages.map((pg, idx) => (
                    <button
                      key={pg.page_number}
                      onClick={() => setActivePageIdx(idx)}
                      className={`px-2.5 py-1 rounded text-xs font-mono transition-colors ${
                        activePageIdx === idx
                          ? "bg-navy-900 text-brass-200"
                          : "bg-ivory-100 text-navy-700 hover:bg-ivory-200"
                      }`}
                    >
                      P{pg.page_number}
                    </button>
                  ))}
                </div>
              </div>
              <pre className="p-4 rounded-lg bg-ivory-100/70 border border-ivory-300 text-xs font-mono text-navy-800 whitespace-pre-wrap max-h-60 overflow-y-auto">
                {result.pages[activePageIdx]?.text || "(Empty page)"}
              </pre>
            </div>
          )}

          {/* Entities + Relations */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="legal-card p-5 space-y-3">
              <h3 className="font-serif text-base font-semibold text-navy-900">
                {t("intelligence.entitiesTitle")} ({result.entities?.length || 0})
              </h3>
              <div className="flex flex-wrap gap-1.5 max-h-60 overflow-y-auto">
                {(result.entities || []).map((ent, i) => (
                  <span
                    key={i}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-xs ${
                      ENTITY_COLORS[ent.label] || ENTITY_COLORS.DATE
                    }`}
                  >
                    <span className="font-medium">{ent.text}</span>
                    <span className="font-mono text-[10px] opacity-75">{ent.label}</span>
                  </span>
                ))}
              </div>
            </div>

            <div className="legal-card p-5 space-y-3">
              <h3 className="font-serif text-base font-semibold text-navy-900">
                {t("intelligence.relationsTitle")} ({result.relations?.length || 0})
              </h3>
              <div className="space-y-1.5 max-h-60 overflow-y-auto">
                {(result.relations || []).map((rel, i) => (
                  <div
                    key={i}
                    className="flex items-center gap-2 text-xs p-2 rounded-lg bg-ivory-100/70 border border-ivory-200"
                  >
                    <Link2 className="w-3.5 h-3.5 text-teal-600 shrink-0" />
                    <span className="font-medium text-navy-900">{rel.subject}</span>
                    <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-teal-50 text-teal-700">
                      {rel.relation}
                    </span>
                    <span className="text-navy-700 truncate">{rel.object}</span>
                  </div>
                ))}
                {!result.relations?.length && (
                  <p className="text-xs text-navy-400">No relation triples extracted.</p>
                )}
              </div>
            </div>
          </div>

          {/* Rhetorical Role Tagged Paragraphs */}
          <div className="legal-card p-5 space-y-3">
            <h3 className="font-serif text-base font-semibold text-navy-900">
              Rhetorical Role Segmentation ({result.rhetorical_paragraphs?.length || 0} paragraphs)
            </h3>
            <div className="space-y-2 max-h-80 overflow-y-auto">
              {(result.rhetorical_paragraphs || []).map((p, i) => (
                <div key={i} className="p-3 rounded-lg border border-ivory-300 bg-ivory-50/40 text-xs space-y-1">
                  <div className="flex items-center justify-between">
                    <span
                      className={`px-2 py-0.5 rounded-full border text-[10px] font-semibold ${
                        ROLE_COLORS[p.predicted_role] || ROLE_COLORS.PROCEDURAL
                      }`}
                    >
                      {p.predicted_role}
                    </span>
                    <span className="font-mono text-[11px] text-navy-500">
                      Conf: {p.confidence ? (p.confidence * 100).toFixed(1) : "—"}%
                    </span>
                  </div>
                  <p className="text-navy-800 leading-relaxed">{p.text}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
