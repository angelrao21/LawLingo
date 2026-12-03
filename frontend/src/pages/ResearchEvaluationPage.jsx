import React, { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts";
import { AlertCircle, AlertTriangle, CheckCircle2 } from "lucide-react";
import { api } from "../api/client";
import { ExecutionModeBadge } from "../components/StatusBadge";
import { LegalLoadingState, ModeExplainer } from "../components/MotionPrimitives";

export default function ResearchEvaluationPage() {
  const { t } = useTranslation();
  const [bench, setBench] = useState(null);
  const [models, setModels] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    Promise.all([api.getBenchmarks(), api.getModelsMetadata()])
      .then(([b, m]) => {
        setBench(b);
        setModels(m.models);
      })
      .catch((e) => setError(e.message));
  }, []);

  if (error) {
    return (
      <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex items-center gap-2">
        <AlertCircle className="w-4 h-4" />
        <span>Failed to load benchmarks: {error}</span>
      </div>
    );
  }
  if (!bench) return <LegalLoadingState message={t("common.loading")} />;

  const p3Disjoint = bench.phase3_nlp_benchmark?.benchmark_a_disjoint_10_queries?.results || [];
  const p3Full50 = bench.phase3_nlp_benchmark?.benchmark_b_full_50_queries?.results || [];
  const p4Comp = bench.phase4_nlp_vs_llm?.comparison_results || [];
  const p7 = bench.phase7_research_validation || {};
  const p7Tuning = p7.validation_tuning || {};
  const llmBreakdown = p7.held_out_test_llm_breakdown || bench.phase4_nlp_vs_llm?.llm_mode_breakdown || {};
  const errorRows = p7.error_analysis_rrf_vs_tuned_innovation || [];
  const coefs = models?.precedent_reranker?.feature_coefficients || {};

  return (
    <div className="space-y-5">
      <ModeExplainer
        simpleText={t("evaluation.simpleExplainer")}
        technicalText={t("evaluation.techExplainer")}
      />
      {/* Honest Disclosure Banner */}
      <div className="bg-amber-50 border border-amber-200 rounded-xl p-4 flex items-start gap-3 text-xs text-amber-900">
        <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
        <div>
          <strong className="block mb-0.5">Experimental Limitations &amp; Ground-Truth Disclosure</strong>
          <span>
            {bench.phase3_nlp_benchmark?.benchmark_a_disjoint_10_queries?.disclosure} On Phase 7 live Gemini runs,
            the 20 requests/day free-tier quota was exhausted after 2 full live queries (<code>live_llm</code>, 9,556
            tokens); the remaining 8 queries are reported separately under <code>offline_fallback</code>.
          </span>
        </div>
      </div>

      {/* Phase 7 Validation-Only Tuning Finding */}
      <div className="bg-white rounded-xl border border-teal-200 p-5 space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-teal-600" />
            <h3 className="text-sm font-semibold text-navy-900">
              Phase 7 Research Finding: Validation-Tuned Zero Entity-Weight (<code>alpha_entity = 0.0</code>)
            </h3>
          </div>
          <span className="px-2.5 py-0.5 rounded-full bg-teal-50 text-teal-800 border border-teal-200 font-mono text-xs">
            Val NDCG@5: 0.1861 → 0.2490
          </span>
        </div>
        <p className="text-xs text-slate-600 leading-relaxed">
          Grid search across 20 configurations on the 10-query validation split (zero test-set leakage) selected{" "}
          <code className="font-mono text-navy-900">
            alpha_entity={p7Tuning.best_config?.alpha_entity ?? 0.0}, beta_semantic=
            {p7Tuning.best_config?.beta_semantic ?? 0.0}
          </code>
          . Statutory keyword over-boosting degrades ranking by promoting boilerplate cases that merely cite common
          provisions (e.g., Section 482 CrPC), whereas pure rhetorical-role passage weighting (<code>RR-Only</code>)
          outperforms ordinary <code>BM25 + SBERT + RRF</code> on held-out test <strong>MRR (0.2444 vs 0.2367)</strong>,{" "}
          <strong>MAP (0.1615 vs 0.1542)</strong>, and <strong>NDCG@10 (0.2170 vs 0.2116)</strong>.
        </p>
      </div>

      {/* Chart 1: 7 NLP Methods + Ablations */}
      <div className="bg-white rounded-xl border border-slate-200 p-5">
        <h3 className="text-sm font-semibold text-navy-900 mb-1">
          All 7 NLP Retrieval Methods &amp; Ablations (10 Held-Out Test Queries, Deduplicated NDCG ≤ 1.0)
        </h3>
        <p className="text-xs text-slate-500 mb-4">Comparing P@5, MRR, MAP, and NDCG@10</p>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={p3Disjoint}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="method" tick={{ fontSize: 10 }} interval={0} angle={-15} textAnchor="end" height={60} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip />
              <Legend />
              <Bar dataKey="P@5" fill="#102A43" />
              <Bar dataKey="MRR" fill="#0D9488" />
              <Bar dataKey="MAP" fill="#6366F1" />
              <Bar dataKey="NDCG@10" fill="#14B8A6" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Separated Live vs Partial vs Offline LLM Breakdown */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 space-y-3">
        <h3 className="text-sm font-semibold text-navy-900">
          Gemini (<code>gemini-3-flash-preview</code>) Mode-Separated Evaluation vs. NLP Pipelines
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
              <tr>
                <th className="py-2 px-3">Pipeline / Subset</th>
                <th className="py-2 px-3">Mode</th>
                <th className="py-2 px-3">Queries</th>
                <th className="py-2 px-3">P@5</th>
                <th className="py-2 px-3">MRR</th>
                <th className="py-2 px-3">MAP</th>
                <th className="py-2 px-3">NDCG@10</th>
                <th className="py-2 px-3">Latency (ms)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono">
              {p4Comp.slice(0, 3).map((row) => (
                <tr key={row.method} className="hover:bg-slate-50">
                  <td className="py-2 px-3 font-sans font-medium text-navy-900">{row.method}</td>
                  <td className="py-2 px-3 font-sans text-teal-700">Local NLP</td>
                  <td className="py-2 px-3">{row.num_queries}</td>
                  <td className="py-2 px-3">{row["P@5"]}</td>
                  <td className="py-2 px-3">{row.MRR}</td>
                  <td className="py-2 px-3">{row.MAP}</td>
                  <td className="py-2 px-3">{row["NDCG@10"]}</td>
                  <td className="py-2 px-3">{row.mean_latency_ms}</td>
                </tr>
              ))}
              {llmBreakdown.fully_live_only?.num_queries > 0 && (
                <tr className="bg-emerald-50/40">
                  <td className="py-2 px-3 font-sans font-medium text-navy-900">Gemini (Fully Live Subset)</td>
                  <td className="py-2 px-3 font-sans">
                    <ExecutionModeBadge mode="live_llm" />
                  </td>
                  <td className="py-2 px-3">{llmBreakdown.fully_live_only.num_queries}</td>
                  <td className="py-2 px-3">{llmBreakdown.fully_live_only["P@5"]}</td>
                  <td className="py-2 px-3">{llmBreakdown.fully_live_only.MRR}</td>
                  <td className="py-2 px-3">{llmBreakdown.fully_live_only.MAP}</td>
                  <td className="py-2 px-3">{llmBreakdown.fully_live_only["NDCG@10"]}</td>
                  <td className="py-2 px-3">{llmBreakdown.fully_live_only.mean_latency_ms}</td>
                </tr>
              )}
              {llmBreakdown.offline_fallback_only?.num_queries > 0 && (
                <tr className="bg-slate-50">
                  <td className="py-2 px-3 font-sans font-medium text-slate-700">Gemini (Quota Fallback Subset)</td>
                  <td className="py-2 px-3 font-sans">
                    <ExecutionModeBadge mode="offline_fallback" />
                  </td>
                  <td className="py-2 px-3">{llmBreakdown.offline_fallback_only.num_queries}</td>
                  <td className="py-2 px-3">{llmBreakdown.offline_fallback_only["P@5"]}</td>
                  <td className="py-2 px-3">{llmBreakdown.offline_fallback_only.MRR}</td>
                  <td className="py-2 px-3">{llmBreakdown.offline_fallback_only.MAP}</td>
                  <td className="py-2 px-3">{llmBreakdown.offline_fallback_only["NDCG@10"]}</td>
                  <td className="py-2 px-3">{llmBreakdown.offline_fallback_only.mean_latency_ms}</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* 50-Query Ablation + Reranker Coefficients + Per-Query Error Analysis */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="bg-white rounded-xl border border-slate-200 p-5 space-y-3">
          <h3 className="text-sm font-semibold text-navy-900">
            50-Query Ablation (174 Graded Pairs)
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                <tr>
                  <th className="py-2 px-2">Method</th>
                  <th className="py-2 px-2">P@5</th>
                  <th className="py-2 px-2">R@5</th>
                  <th className="py-2 px-2">MRR</th>
                  <th className="py-2 px-2">NDCG@5</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                {p3Full50.map((r) => (
                  <tr key={r.method}>
                    <td className="py-1.5 px-2 font-sans text-slate-800">{r.method}</td>
                    <td className="py-1.5 px-2">{r["P@5"]}</td>
                    <td className="py-1.5 px-2">{r["R@5"]}</td>
                    <td className="py-1.5 px-2">{r.MRR}</td>
                    <td className="py-1.5 px-2">{r["NDCG@5"]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5 space-y-3">
          <h3 className="text-sm font-semibold text-navy-900">
            Per-Query Error Analysis (RRF vs. Tuned Innovation)
          </h3>
          <div className="overflow-x-auto max-h-64">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                <tr>
                  <th className="py-1.5 px-2">Query</th>
                  <th className="py-1.5 px-2">RRF NDCG@5</th>
                  <th className="py-1.5 px-2">Tuned NDCG@5</th>
                  <th className="py-1.5 px-2">Delta</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                {errorRows.map((er) => (
                  <tr key={er.query_id}>
                    <td className="py-1.5 px-2 font-sans text-slate-700">
                      <strong className="text-navy-900">{er.query_id}</strong> ({er.domain})
                    </td>
                    <td className="py-1.5 px-2">{er.rrf_ndcg5}</td>
                    <td className="py-1.5 px-2">{er.innov_ndcg5}</td>
                    <td
                      className={`py-1.5 px-2 font-semibold ${
                        er.delta_ndcg5 > 0
                          ? "text-teal-700"
                          : er.delta_ndcg5 < 0
                          ? "text-rose-700"
                          : "text-slate-400"
                      }`}
                    >
                      {er.delta_ndcg5 > 0 ? `+${er.delta_ndcg5}` : er.delta_ndcg5}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {Object.keys(coefs).length > 0 && (
            <div className="pt-2 border-t border-slate-100 text-[11px] font-mono text-slate-500">
              LR Reranker v1 top weights: lexical_jaccard ({coefs.lexical_jaccard}), section_overlap (
              {coefs.section_overlap}), rrf_norm ({coefs.rrf_score_norm})
            </div>
          )}
        </div>
      </div>

      {/* Phase 10 Retrieval Improvements & Reranker v2 */}
      {bench.phase10_research_validation && (
        <div className="legal-card border-brass-300 p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="font-serif text-base font-semibold text-navy-900">
              Phase 10 Retrieval Tuning &amp; Reranker v2 (10 Held-Out Disjoint Queries)
            </h3>
            <span className="px-2.5 py-0.5 rounded-full bg-teal-50 text-teal-800 border border-teal-200 font-mono text-[11px]">
              Reranker v2 Test AUC: {bench.phase10_research_validation.reranker_v2?.test_pairwise_roc_auc}
            </span>
          </div>
          <p className="text-xs text-navy-600">
            Validation-only RRF tuning (best{" "}
            <code>
              k={bench.phase10_research_validation.rrf_validation_tuning?.best_config?.rrf_k},{" "}
              {bench.phase10_research_validation.rrf_validation_tuning?.best_config?.w_bm25}:
              {bench.phase10_research_validation.rrf_validation_tuning?.best_config?.w_sem}
            </code>
            , Val NDCG@10={bench.phase10_research_validation.rrf_validation_tuning?.best_val_ndcg_at_10}) and Reranker
            v2 (<code>{bench.phase10_research_validation.reranker_v2?.best_model_name}</code>).{" "}
            {bench.phase10_research_validation.benchmark_audit?.human_annotation_queue_rows} unverified candidate pairs
            exported for human review.
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-ivory-100 text-navy-700 border-b border-ivory-300">
                <tr>
                  <th className="py-2 px-3">Method</th>
                  <th className="py-2 px-3">P@5</th>
                  <th className="py-2 px-3">R@5</th>
                  <th className="py-2 px-3">MRR</th>
                  <th className="py-2 px-3">MAP</th>
                  <th className="py-2 px-3">NDCG@5</th>
                  <th className="py-2 px-3">NDCG@10</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-ivory-200 font-mono">
                {(bench.phase10_research_validation.held_out_test_comparison || []).map((row) => (
                  <tr
                    key={row.method}
                    className={
                      row.method.includes("Phase 7") || row.method.includes("v2") ? "bg-teal-50/50 font-semibold" : ""
                    }
                  >
                    <td className="py-1.5 px-3 font-sans text-navy-900">{row.method}</td>
                    <td className="py-1.5 px-3">{row.precision_at_5}</td>
                    <td className="py-1.5 px-3">{row.recall_at_5}</td>
                    <td className="py-1.5 px-3">{row.mrr}</td>
                    <td className="py-1.5 px-3">{row.map}</td>
                    <td className="py-1.5 px-3">{row.ndcg_at_5}</td>
                    <td className="py-1.5 px-3">{row.ndcg_at_10}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
