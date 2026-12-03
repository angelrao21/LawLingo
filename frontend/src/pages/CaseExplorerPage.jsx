import React, { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Search, ChevronLeft, ChevronRight, FileText, Loader2, AlertCircle } from "lucide-react";
import { api } from "../api/client";
import { ModeExplainer } from "../components/MotionPrimitives";

export default function CaseExplorerPage({ initialCaseId }) {
  const { t } = useTranslation();
  const [search, setSearch] = useState("");
  const [year, setYear] = useState("");
  const [offset, setOffset] = useState(0);
  const limit = 15;

  const [listData, setListData] = useState({ total: 0, cases: [] });
  const [selectedCase, setSelectedCase] = useState(null);
  const [citations, setCitations] = useState(null);
  const [loadingList, setLoadingList] = useState(false);
  const [loadingCase, setLoadingCase] = useState(false);
  const [error, setError] = useState(null);

  const fetchList = async (newOffset = offset) => {
    setLoadingList(true);
    setError(null);
    try {
      const res = await api.listCases({ search, year, limit, offset: newOffset });
      setListData(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoadingList(false);
    }
  };

  const openCase = async (docKey) => {
    if (!docKey) return;
    setLoadingCase(true);
    try {
      const [detail, cits] = await Promise.all([
        api.getJudgment(docKey),
        api.getJudgmentCitations(docKey),
      ]);
      setSelectedCase(detail);
      setCitations(cits);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoadingCase(false);
    }
  };

  useEffect(() => {
    fetchList(0);
  }, [year]);

  useEffect(() => {
    if (initialCaseId) {
      openCase(initialCaseId);
    }
  }, [initialCaseId]);

  return (
    <div className="space-y-5">
      <ModeExplainer
        simpleText={t("cases.simpleExplainer")}
        technicalText={t("cases.techExplainer")}
      />
      <div className="legal-card p-4 flex flex-wrap items-center justify-between gap-3">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            setOffset(0);
            fetchList(0);
          }}
          className="flex flex-wrap items-center gap-2 flex-1"
        >
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search by party name, citation, or INSC ID..."
            className="flex-1 min-w-[220px] rounded-lg border border-slate-300 px-3 py-1.5 text-xs"
          />
          <select
            value={year}
            onChange={(e) => {
              setYear(e.target.value);
              setOffset(0);
            }}
            className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs bg-white"
          >
            <option value="">All Years (2023–2025)</option>
            <option value="2023">2023</option>
            <option value="2024">2024</option>
            <option value="2025">2025</option>
          </select>
          <button
            type="submit"
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-teal-600 hover:bg-teal-700 text-white text-xs font-medium"
          >
            <Search className="w-3.5 h-3.5" />
            <span>Filter</span>
          </button>
        </form>
        <span className="text-xs font-mono text-slate-500">{listData.total.toLocaleString()} cases</span>
      </div>

      {error && (
        <div className="p-3 rounded-lg bg-rose-50 border border-rose-200 text-rose-800 text-xs flex items-center gap-2">
          <AlertCircle className="w-4 h-4" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Case List */}
        <div className="lg:col-span-5 bg-white rounded-xl border border-slate-200 overflow-hidden flex flex-col">
          <div className="divide-y divide-slate-100 max-h-[540px] overflow-y-auto">
            {loadingList ? (
              <div className="p-6 text-xs text-slate-500 flex items-center gap-2">
                <Loader2 className="w-4 h-4 animate-spin" /> Loading cases...
              </div>
            ) : (
              listData.cases.map((c) => (
                <button
                  key={c.document_key}
                  onClick={() => openCase(c.document_key)}
                  className={`w-full text-left p-3.5 hover:bg-slate-50 transition-colors ${
                    selectedCase?.document_key === c.document_key ? "bg-teal-50/60 border-l-2 border-teal-600" : ""
                  }`}
                >
                  <div className="text-xs font-semibold text-navy-900 line-clamp-1">{c.case_name}</div>
                  <div className="text-[11px] font-mono text-slate-500 mt-1 flex flex-wrap gap-2">
                    <span>{c.document_key}</span>
                    {c.citation && <span>• {c.citation}</span>}
                    {c.decision_date && <span>• {c.decision_date}</span>}
                  </div>
                </button>
              ))
            )}
          </div>

          <div className="p-3 border-t border-slate-200 bg-slate-50 flex items-center justify-between text-xs">
            <button
              disabled={offset === 0}
              onClick={() => {
                const next = Math.max(0, offset - limit);
                setOffset(next);
                fetchList(next);
              }}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-slate-300 bg-white disabled:opacity-40"
            >
              <ChevronLeft className="w-3.5 h-3.5" /> Prev
            </button>
            <span className="font-mono text-slate-500">
              {offset + 1}–{Math.min(offset + limit, listData.total)} of {listData.total}
            </span>
            <button
              disabled={offset + limit >= listData.total}
              onClick={() => {
                const next = offset + limit;
                setOffset(next);
                fetchList(next);
              }}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-slate-300 bg-white disabled:opacity-40"
            >
              Next <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Judgment Reader */}
        <div className="lg:col-span-7 bg-white rounded-xl border border-slate-200 p-5 space-y-4">
          {loadingCase ? (
            <div className="p-8 text-xs text-slate-500 flex items-center gap-2">
              <Loader2 className="w-4 h-4 animate-spin" /> Loading judgment text...
            </div>
          ) : selectedCase ? (
            <>
              <div className="border-b border-slate-200 pb-3 space-y-1">
                <h3 className="text-sm font-semibold text-navy-900">{selectedCase.case_name}</h3>
                <div className="text-xs font-mono text-slate-500 flex flex-wrap gap-3">
                  <span>{selectedCase.document_key}</span>
                  <span>{selectedCase.citation}</span>
                  <span>Words: {selectedCase.total_words?.toLocaleString()}</span>
                </div>
                <div className="text-[11px] font-mono text-teal-700">
                  Source: {selectedCase.provenance_path}
                </div>
              </div>

              {citations && (
                <div className="text-xs space-y-1.5">
                  <div className="font-semibold text-navy-900">
                    Extracted Citations ({citations.total_citations}) — Intra-Corpus:{" "}
                    {citations.resolved_intra_corpus?.length || 0}
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {(citations.resolved_intra_corpus || []).slice(0, 8).map((c, i) => (
                      <button
                        key={i}
                        onClick={() => openCase(c.target_document_key)}
                        className="px-2 py-0.5 rounded bg-teal-50 text-teal-800 border border-teal-200 font-mono text-[11px] hover:bg-teal-100"
                      >
                        {c.target_document_key}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              <pre className="p-4 rounded-lg bg-slate-50 border border-slate-200 text-xs font-mono text-slate-700 whitespace-pre-wrap max-h-[380px] overflow-y-auto leading-relaxed">
                {selectedCase.full_text}
              </pre>
            </>
          ) : (
            <div className="p-12 text-center text-xs text-slate-400 space-y-2">
              <FileText className="w-8 h-8 mx-auto text-slate-300" />
              <p>Select a judgment from the list to inspect full text, citations, and provenance.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
