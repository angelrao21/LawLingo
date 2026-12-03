import React, { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { AnimatePresence, motion } from "framer-motion";
import {
  BookOpen,
  Calendar,
  CheckCircle2,
  FileText,
  GitBranch,
  Languages,
  Library,
  Loader2,
  MessageSquarePlus,
  Paperclip,
  RotateCcw,
  Scale,
  Send,
  Sparkles,
  X,
} from "lucide-react";
import { api } from "../api/client";
import { usePreferences } from "../context/PreferencesContext";
import { ExecutionModeBadge, ROLE_COLORS } from "../components/StatusBadge";
import { LegalLoadingState } from "../components/MotionPrimitives";
import DocumentIntelligencePage from "./DocumentIntelligencePage";
import CaseExplorerPage from "./CaseExplorerPage";
import CitationNetworkPage from "./CitationNetworkPage";

const NLP_METHODS = [
  { id: "rr_entity_hybrid", label: "RR + Entity Hybrid (Best Overall)" },
  { id: "supervised_reranker", label: "Supervised LR Reranker" },
  { id: "rrf", label: "BM25 + SBERT + RRF" },
  { id: "sbert", label: "Pretrained SBERT" },
  { id: "bm25", label: "BM25 (legal_tokenize)" },
  { id: "tfidf", label: "TF-IDF Baseline" },
  { id: "bow", label: "Bag-of-Words Baseline" },
];

export default function AIWorkspacePage({ initialQuery, initialCaseId, onConsumedInitial }) {
  const { t } = useTranslation();
  const { mode: explanationMode, language } = usePreferences();

  const [sessionId, setSessionId] = useState(() => `sess_${Date.now()}`);
  const [intelligenceMode, setIntelligenceMode] = useState("smart"); // smart | nlp | llm | compare
  const [nlpMethod, setNlpMethod] = useState("rr_entity_hybrid");
  const [topK, setTopK] = useState(5);
  const [queryDate, setQueryDate] = useState("");
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState([]);
  const [samples, setSamples] = useState([]);
  const [loading, setLoading] = useState(false);
  const [attachedDoc, setAttachedDoc] = useState(null);

  // Contextual Drawer: null | 'doc' | 'cases' | 'citations'
  const [drawerTab, setDrawerTab] = useState(null);
  const [drawerCaseId, setDrawerCaseId] = useState(null);
  const didRunInitialRef = useRef(false);

  useEffect(() => {
    api.getSampleQueries().then(setSamples).catch(() => {});
  }, []);

  useEffect(() => {
    if (initialCaseId) {
      setDrawerCaseId(initialCaseId);
      setDrawerTab("cases");
      if (onConsumedInitial) onConsumedInitial();
    }
  }, [initialCaseId]);

  useEffect(() => {
    if (initialQuery && !didRunInitialRef.current) {
      didRunInitialRef.current = true;
      sendMessage(initialQuery);
      if (onConsumedInitial) onConsumedInitial();
    }
  }, [initialQuery]);

  const sendMessage = async (textOverride = null) => {
    const clean = (textOverride ?? input).trim();
    if (!clean || clean.length < 2) return;

    if (!textOverride) setInput("");
    setMessages((prev) => [...prev, { role: "user", text: clean }]);
    setLoading(true);

    try {
      const res = await api.assistantChat({
        session_id: sessionId,
        message: clean,
        intelligence_mode: intelligenceMode,
        nlp_method: nlpMethod,
        explanation_mode: explanationMode,
        language,
        top_k: Number(topK),
        query_date: queryDate || null,
        attached_document: attachedDoc,
      });
      setMessages((prev) => [...prev, { role: "assistant", data: res }]);
    } catch (err) {
      setMessages((prev) => [...prev, { role: "error", text: err.message }]);
    } finally {
      setLoading(false);
    }
  };

  const handlePdfAttach = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoading(true);
    try {
      const analyzed = await api.analyzePdf(file, 5);
      setAttachedDoc(analyzed);
      setDrawerTab("doc");
      const summaryLine = (analyzed.extractive_summary || []).map((s) => s.sentence).slice(0, 2).join(" ");
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          data: {
            intent: "document_analysis",
            intelligence_mode: intelligenceMode,
            answer: `Attached "${file.name}" (${analyzed.total_pages} pages, ${analyzed.entities?.length || 0} legal entities). ${summaryLine}`,
            nlp_results: [],
            disclaimer:
              "Extracted via PyMuPDF and analyzed with local LegalNER & Rhetorical Role models. Open the Document Intelligence drawer for page-by-page inspection.",
          },
        },
      ]);
    } catch (err) {
      setMessages((prev) => [...prev, { role: "error", text: `PDF failed: ${err.message}` }]);
    } finally {
      setLoading(false);
    }
  };

  const handleReset = async () => {
    await api.assistantReset(sessionId).catch(() => {});
    setSessionId(`sess_${Date.now()}`);
    setMessages([]);
    setAttachedDoc(null);
  };

  const renderPrecedent = (item, idx, isLLM = false) => (
    <div
      key={`${item.document_key}_${idx}`}
      className="p-3.5 rounded-xl bg-ivory-100/80 border border-obsidian/15 space-y-2 text-xs"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span className="px-1.5 py-0.5 rounded bg-obsidian text-gold font-mono text-[10px]">
              #{item.rank || idx + 1}
            </span>
            <span className="font-serif text-sm font-semibold text-obsidian truncate">
              {item.case_name || item.document_key}
            </span>
          </div>
          <div className="font-mono text-[11px] text-forest/75 flex flex-wrap gap-2.5 mt-0.5">
            <span>{item.document_key}</span>
            {item.citation && <span>{item.citation}</span>}
            {item.decision_date && <span>{item.decision_date}</span>}
          </div>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          {item.rhetorical_role && (
            <span
              className={`px-2 py-0.5 rounded-full border text-[10px] font-medium ${
                ROLE_COLORS[item.rhetorical_role] || ROLE_COLORS.PROCEDURAL
              }`}
            >
              {item.rhetorical_role}
            </span>
          )}
          <span className="px-2 py-0.5 rounded-full bg-white border border-obsidian/15 font-mono text-[11px]">
            {Number(isLLM ? item.relevance_score : item.score || 0).toFixed(4)}
          </span>
        </div>
      </div>

      {isLLM && item.relevance_reasoning && (
        <p className="text-forest bg-white/80 p-2 rounded border border-obsidian/10">
          <strong>Reasoning:</strong> {item.relevance_reasoning}
        </p>
      )}

      {(item.supporting_passages?.[0]?.excerpt || item.snippet) && (
        <p className="text-obsidian/90 leading-relaxed bg-white p-2.5 rounded-lg border border-obsidian/10">
          “{item.supporting_passages?.[0]?.excerpt || item.snippet}”
          {item.supporting_passages?.[0]?.page_start && (
            <span className="ml-1.5 font-mono text-[10px] text-forest/60">
              (p.{item.supporting_passages[0].page_start})
            </span>
          )}
        </p>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
        <div className="flex flex-wrap gap-1">
          {(item.verified_citations || []).slice(0, 2).map((c, i) => (
            <span
              key={i}
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-emerald-50 text-emerald-800 border border-emerald-200 font-mono text-[10px]"
            >
              <CheckCircle2 className="w-3 h-3" />
              {c}
            </span>
          ))}
        </div>

        <div className="flex items-center gap-3 text-[11px] font-medium">
          <button
            type="button"
            onClick={() => sendMessage(`Explain what ${item.document_key} held in detail`)}
            className="text-gold-dark hover:text-obsidian inline-flex items-center gap-1"
          >
            <MessageSquarePlus className="w-3 h-3" />
            {t("workspace.followUp")}
          </button>
          <button
            type="button"
            onClick={() => {
              setDrawerCaseId(item.document_key);
              setDrawerTab("cases");
            }}
            className="text-obsidian/80 hover:text-obsidian inline-flex items-center gap-1"
          >
            <BookOpen className="w-3 h-3" />
            {t("workspace.inspectCase")}
          </button>
          <button
            type="button"
            onClick={() => {
              setDrawerCaseId(item.document_key);
              setDrawerTab("citations");
            }}
            className="text-obsidian/80 hover:text-obsidian inline-flex items-center gap-1"
          >
            <GitBranch className="w-3 h-3" />
            {t("workspace.exploreCitations")}
          </button>
        </div>
      </div>
    </div>
  );

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6 space-y-4">
      {/* Workspace Top Bar */}
      <div className="editorial-panel p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-lg bg-ivory-200 p-0.5 border border-obsidian/10">
            {[
              { id: "smart", label: t("workspace.modeSmart") },
              { id: "nlp", label: t("workspace.modeNlp") },
              { id: "llm", label: t("workspace.modeLlm") },
              { id: "compare", label: t("workspace.modeCompare") },
            ].map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setIntelligenceMode(m.id)}
                className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${
                  intelligenceMode === m.id
                    ? "bg-obsidian text-gold"
                    : "text-forest hover:text-obsidian"
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          {intelligenceMode !== "llm" && (
            <select
              value={nlpMethod}
              onChange={(e) => setNlpMethod(e.target.value)}
              aria-label="NLP method"
              className="rounded-lg border border-obsidian/20 bg-white px-2.5 py-1.5 text-xs text-obsidian"
            >
              {NLP_METHODS.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          )}

          <div className="inline-flex items-center gap-1.5 text-xs">
            <Calendar className="w-3.5 h-3.5 text-gold-dark" />
            <input
              type="date"
              value={queryDate}
              onChange={(e) => setQueryDate(e.target.value)}
              aria-label="Query cutoff date"
              className="rounded-lg border border-obsidian/20 bg-white px-2 py-1 text-xs"
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <button
            type="button"
            onClick={() => setDrawerTab(drawerTab === "doc" ? null : "doc")}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border font-medium transition-colors ${
              drawerTab === "doc"
                ? "bg-obsidian text-gold border-obsidian"
                : "bg-white text-obsidian border-obsidian/20 hover:border-gold"
            }`}
          >
            <FileText className="w-3.5 h-3.5" />
            <span>{t("workspace.tabDoc")}</span>
          </button>
          <button
            type="button"
            onClick={() => setDrawerTab(drawerTab === "cases" ? null : "cases")}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border font-medium transition-colors ${
              drawerTab === "cases"
                ? "bg-obsidian text-gold border-obsidian"
                : "bg-white text-obsidian border-obsidian/20 hover:border-gold"
            }`}
          >
            <Library className="w-3.5 h-3.5" />
            <span>{t("workspace.tabCases")}</span>
          </button>
          <button
            type="button"
            onClick={() => setDrawerTab(drawerTab === "citations" ? null : "citations")}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border font-medium transition-colors ${
              drawerTab === "citations"
                ? "bg-obsidian text-gold border-obsidian"
                : "bg-white text-obsidian border-obsidian/20 hover:border-gold"
            }`}
          >
            <GitBranch className="w-3.5 h-3.5" />
            <span>{t("workspace.tabCitations")}</span>
          </button>
          <button
            type="button"
            onClick={handleReset}
            title={t("workspace.newSession")}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-obsidian/20 text-forest hover:text-obsidian bg-white"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Main Split: Conversation + Optional Contextual Drawer */}
      <div className={`grid grid-cols-1 ${drawerTab ? "lg:grid-cols-12" : ""} gap-5`}>
        <div className={`${drawerTab ? "lg:col-span-6" : "max-w-4xl w-full mx-auto"} flex flex-col space-y-4`}>
          {/* Conversation Stream */}
          <div className="editorial-panel p-5 min-h-[420px] max-h-[62vh] overflow-y-auto space-y-5">
            {messages.length === 0 && (
              <div className="py-10 text-center space-y-4">
                <div className="w-12 h-12 rounded-full bg-obsidian text-gold mx-auto flex items-center justify-center">
                  <Sparkles className="w-5 h-5" />
                </div>
                <div className="space-y-1">
                  <h2 className="font-serif text-xl font-semibold text-obsidian">
                    {t("workspace.title")}
                  </h2>
                  <p className="text-xs sm:text-sm text-forest/75 max-w-md mx-auto">
                    {explanationMode === "simple" ? t("search.simpleExplainer") : t("search.techExplainer")}
                  </p>
                </div>
                {samples.length > 0 && (
                  <div className="flex flex-wrap justify-center gap-2 pt-2">
                    {samples.slice(0, 4).map((s, i) => (
                      <button
                        key={i}
                        type="button"
                        onClick={() => sendMessage(s.query)}
                        className="px-3 py-1.5 rounded-full bg-ivory-100 hover:bg-gold/25 border border-obsidian/15 text-xs text-obsidian transition-colors"
                      >
                        {s.title}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}

            {messages.map((msg, idx) => {
              if (msg.role === "user") {
                return (
                  <div key={idx} className="flex justify-end">
                    <div className="max-w-[85%] rounded-2xl rounded-tr-sm bg-obsidian text-ivory-100 px-4 py-3 text-sm">
                      {msg.text}
                    </div>
                  </div>
                );
              }
              if (msg.role === "error") {
                return (
                  <div key={idx} className="p-3 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs">
                    {msg.text}
                  </div>
                );
              }
              const d = msg.data || {};
              return (
                <div key={idx} className="space-y-3 border-l-2 border-gold pl-4">
                  <div className="flex flex-wrap items-center gap-2 text-[11px]">
                    <span className="px-2 py-0.5 rounded bg-ivory-200 text-obsidian font-mono">
                      intent: {d.intent}
                    </span>
                    <span className="px-2 py-0.5 rounded bg-obsidian text-gold font-mono">
                      {d.intelligence_mode}
                    </span>
                    {d.llm_result?.execution_mode && (
                      <ExecutionModeBadge mode={d.llm_result.execution_mode} />
                    )}
                    {d.latency_ms && (
                      <span className="font-mono text-forest/60">{d.latency_ms} ms</span>
                    )}
                  </div>

                  {d.translation_used && (
                    <div className="p-2.5 rounded-lg bg-gold/15 border border-gold/40 text-xs flex flex-wrap items-center gap-2">
                      <Languages className="w-3.5 h-3.5 text-gold-dark" />
                      <span>
                        <strong>{d.original_query}</strong> →{" "}
                        <span className="font-mono">{d.translated_query}</span> ({d.translation_mode})
                      </span>
                    </div>
                  )}

                  <p className="text-sm text-obsidian leading-relaxed">{d.answer}</p>

                  {d.comparison && (
                    <div className="p-2.5 rounded-lg bg-ivory-100 border border-obsidian/15 text-xs font-mono flex items-center gap-3">
                      <Scale className="w-3.5 h-3.5 text-gold-dark" />
                      <span>
                        Jaccard Overlap: {(d.comparison.jaccard_overlap * 100).toFixed(1)}% (
                        {d.comparison.shared_document_keys?.length || 0} shared)
                      </span>
                    </div>
                  )}

                  {d.nlp_results?.length > 0 && (
                    <div className="space-y-2">
                      {d.nlp_results.slice(0, 3).map((r, i) => renderPrecedent(r, i, false))}
                    </div>
                  )}

                  {d.llm_result?.precedents?.length > 0 && (
                    <div className="space-y-2 pt-1">
                      <div className="text-[11px] font-mono uppercase text-forest/70">
                        LLM 3-Stage Precedents ({d.llm_result.model})
                      </div>
                      {d.llm_result.precedents.slice(0, 3).map((r, i) => renderPrecedent(r, i, true))}
                    </div>
                  )}

                  {d.disclaimer && (
                    <p className="text-[11px] text-forest/65 italic">{d.disclaimer}</p>
                  )}
                </div>
              );
            })}

            {loading && <LegalLoadingState message={t("search.loading")} />}
          </div>

          {/* Input Composer */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              sendMessage();
            }}
            className="editorial-panel p-3 flex flex-wrap sm:flex-nowrap items-center gap-2"
          >
            <label
              title={t("workspace.uploadPdf")}
              className="p-2 rounded-lg border border-obsidian/20 bg-ivory-100 hover:bg-gold/20 text-obsidian cursor-pointer shrink-0"
            >
              <Paperclip className="w-4 h-4" />
              <input type="file" accept=".pdf" onChange={handlePdfAttach} className="hidden" />
            </label>
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={t("workspace.inputPlaceholder")}
              className="flex-1 min-w-[180px] bg-transparent text-sm text-obsidian px-2 py-1.5 focus:outline-none"
            />
            <button
              type="submit"
              disabled={loading}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-obsidian hover:bg-forest text-gold font-semibold text-xs transition-colors disabled:opacity-50 shrink-0"
            >
              {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Send className="w-3.5 h-3.5" />}
              <span>{t("workspace.send")}</span>
            </button>
          </form>
        </div>

        {/* Contextual Slide-In Panel */}
        <AnimatePresence>
          {drawerTab && (
            <motion.div
              initial={{ opacity: 0, x: 16 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: 16 }}
              transition={{ duration: 0.22 }}
              className="lg:col-span-6 editorial-panel p-4 max-h-[78vh] overflow-y-auto space-y-3"
            >
              <div className="flex items-center justify-between border-b border-obsidian/15 pb-2.5">
                <span className="font-serif text-base font-semibold text-obsidian">
                  {drawerTab === "doc"
                    ? t("workspace.tabDoc")
                    : drawerTab === "cases"
                    ? t("workspace.tabCases")
                    : t("workspace.tabCitations")}
                </span>
                <button
                  type="button"
                  onClick={() => setDrawerTab(null)}
                  className="p-1 rounded-md hover:bg-ivory-200 text-obsidian"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
              {drawerTab === "doc" && <DocumentIntelligencePage />}
              {drawerTab === "cases" && <CaseExplorerPage initialCaseId={drawerCaseId} />}
              {drawerTab === "citations" && (
                <CitationNetworkPage
                  onOpenCase={(dk) => {
                    setDrawerCaseId(dk);
                    setDrawerTab("cases");
                  }}
                />
              )}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}
