import React, { useState } from "react";
import { AlertCircle, CheckCircle2, Loader2, Scale, Search } from "lucide-react";
import { api } from "../api/client";
import { ExecutionModeBadge } from "../components/StatusBadge";

export default function NLPVersusLLMArena() {
  const [query, setQuery] = useState("Section 482 CrPC quashing criminal proceedings abuse of process");
  const [forceFallback, setForceFallback] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [res, setRes] = useState(null);

  const runArena = async (e) => {
    e.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const data = await api.compareSearch({
        query: query.trim(),
        nlp_method: "rr_entity_hybrid",
        top_k: 5,
        force_fallback: forceFallback,
      });
      setRes(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      <form onSubmit={runArena} className="editorial-panel p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="font-serif text-lg font-semibold text-obsidian">
              Independent NLP vs. LLM Arena
            </h3>
            <p className="text-xs text-forest/75">
              Run one legal query through both independent pipelines side-by-side without declaring an ungrounded winner.
            </p>
          </div>
          <label className="inline-flex items-center gap-1.5 text-xs text-forest cursor-pointer">
            <input
              type="checkbox"
              checked={forceFallback}
              onChange={(e) => setForceFallback(e.target.checked)}
            />
            <span>Force Offline Fallback</span>
          </label>
        </div>

        <div className="flex flex-col sm:flex-row gap-2">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="flex-1 rounded-lg border border-obsidian/20 bg-white px-3.5 py-2 text-sm text-obsidian"
          />
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center justify-center gap-2 px-5 py-2 rounded-lg bg-obsidian hover:bg-forest text-gold text-xs font-semibold disabled:opacity-50"
          >
            {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Search className="w-3.5 h-3.5" />}
            <span>Run Arena Comparison</span>
          </button>
        </div>
      </form>

      {error && (
        <div className="p-3 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex items-center gap-2">
          <AlertCircle className="w-4 h-4" />
          <span>{error}</span>
        </div>
      )}

      {res && (
        <div className="space-y-4">
          <div className="editorial-panel p-4 flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex items-center gap-2 font-semibold text-obsidian">
              <Scale className="w-4 h-4 text-gold-dark" />
              <span>Jaccard Overlap: {(res.comparison?.jaccard_overlap * 100).toFixed(1)}%</span>
              <span className="font-mono text-forest/70">
                ({res.comparison?.shared_document_keys?.length || 0} shared cases)
              </span>
            </div>
            <ExecutionModeBadge mode={res.llm?.execution_mode} />
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            {/* NLP Column */}
            <div className="editorial-panel p-5 space-y-3">
              <div className="flex items-center justify-between border-b border-obsidian/10 pb-2">
                <span className="font-serif text-base font-semibold text-obsidian">
                  NLP Engine ({res.nlp?.method})
                </span>
                <span className="font-mono text-xs text-teal-800 bg-teal-50 px-2 py-0.5 rounded">
                  {res.nlp?.latency_ms} ms · LLM-Free
                </span>
              </div>
              {(res.nlp?.results || []).map((r, i) => (
                <div key={i} className="p-3 rounded-lg bg-ivory-100 border border-obsidian/10 text-xs space-y-1">
                  <div className="font-semibold text-obsidian">
                    #{i + 1} {r.case_name || r.document_key}
                  </div>
                  <div className="font-mono text-[11px] text-forest/70">
                    {r.document_key} · Score: {Number(r.score || 0).toFixed(4)}
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {(r.verified_citations || []).slice(0, 2).map((c, j) => (
                      <span key={j} className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-800 font-mono text-[10px]">
                        <CheckCircle2 className="w-3 h-3" /> {c}
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </div>

            {/* LLM Column */}
            <div className="editorial-panel p-5 space-y-3">
              <div className="flex items-center justify-between border-b border-obsidian/10 pb-2">
                <span className="font-serif text-base font-semibold text-obsidian">
                  LLM 3-Stage ({res.llm?.model})
                </span>
                <span className="font-mono text-xs text-obsidian bg-gold/25 px-2 py-0.5 rounded">
                  {res.llm?.telemetry?.total_latency_ms} ms
                </span>
              </div>
              {(res.llm?.results || []).map((r, i) => (
                <div key={i} className="p-3 rounded-lg bg-ivory-100 border border-obsidian/10 text-xs space-y-1">
                  <div className="font-semibold text-obsidian">
                    #{i + 1} {r.case_name || r.document_key}
                  </div>
                  <div className="font-mono text-[11px] text-forest/70">
                    {r.document_key} · Score: {Number(r.relevance_score || 0).toFixed(4)}
                  </div>
                  {r.relevance_reasoning && <p className="text-forest/85">{r.relevance_reasoning}</p>}
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
