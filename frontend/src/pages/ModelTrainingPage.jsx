import React, { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts";
import { AlertCircle, Info } from "lucide-react";
import { api } from "../api/client";
import { LegalLoadingState, ModeExplainer } from "../components/MotionPrimitives";

export default function ModelTrainingPage() {
  const { t } = useTranslation();
  const [data, setData] = useState(null);
  const [taskTab, setTaskTab] = useState("ner"); // 'ner' | 'rr'
  const [error, setError] = useState(null);
  const [sliderPct, setSliderPct] = useState(100);

  useEffect(() => {
    api
      .getModelsMetadata()
      .then((res) => setData(res.models))
      .catch((e) => setError(e.message));
  }, []);

  if (error) {
    return (
      <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex items-center gap-2">
        <AlertCircle className="w-4 h-4" />
        <span>Failed to load model metadata: {error}</span>
      </div>
    );
  }
  if (!data) return <LegalLoadingState message={t("common.loading")} />;

  const active = taskTab === "ner" ? data.legal_ner : data.rhetorical_roles;
  const evalData = active?.evaluation || {};
  const meta = active?.metadata || {};
  const logs = evalData.training_logs || [];
  const perClass = evalData.test_evaluation?.per_class || {};
  const perClassChart = Object.entries(perClass)
    .filter(([, v]) => v.support > 0)
    .map(([cls, v]) => ({
      name: cls,
      f1: Number((v.f1 * 100).toFixed(1)),
      precision: Number((v.precision * 100).toFixed(1)),
      recall: Number((v.recall * 100).toFixed(1)),
      support: v.support,
    }));

  const confMatrix = evalData.test_evaluation?.confusion_matrix || null;

  return (
    <div className="space-y-5">
      <ModeExplainer
        simpleText={t("training.simpleExplainer")}
        technicalText={t("training.techExplainer")}
      />
      {/* Architecture Transparency Banner */}
      <div className="legal-card border-brass-300 p-4 flex flex-wrap items-start justify-between gap-3 text-xs">
        <div className="flex items-start gap-2.5">
          <Info className="w-4 h-4 text-teal-700 mt-0.5 shrink-0" />
          <div className="space-y-0.5">
            <div className="font-semibold text-navy-900">
              Actual Backbone: <span className="font-mono">{meta.actual_architecture || evalData.model_architecture}</span>
            </div>
            <p className="text-slate-600">{meta.note}</p>
          </div>
        </div>
        <div className="inline-flex rounded-lg bg-slate-100 p-1">
          <button
            onClick={() => setTaskTab("ner")}
            className={`px-3 py-1.5 rounded-md text-xs font-medium ${
              taskTab === "ner" ? "bg-navy-900 text-white" : "text-slate-600"
            }`}
          >
            LegalNER (8 Classes)
          </button>
          <button
            onClick={() => setTaskTab("rr")}
            className={`px-3 py-1.5 rounded-md text-xs font-medium ${
              taskTab === "rr" ? "bg-navy-900 text-white" : "text-slate-600"
            }`}
          >
            Rhetorical Roles
          </button>
        </div>
      </div>

      {/* Hyperparameters + Summary */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs">
        <div className="bg-white rounded-xl border border-slate-200 p-4">
          <span className="text-slate-500 block">Best Epoch</span>
          <span className="text-xl font-semibold text-navy-900">{evalData.best_epoch}</span>
        </div>
        <div className="bg-white rounded-xl border border-slate-200 p-4">
          <span className="text-slate-500 block">Learning Rate / Batch</span>
          <span className="text-base font-mono font-semibold text-navy-900">
            {evalData.hyperparameters?.learning_rate} / {evalData.hyperparameters?.batch_size}
          </span>
        </div>
        <div className="bg-white rounded-xl border border-slate-200 p-4">
          <span className="text-slate-500 block">Test Primary Metric</span>
          <span className="text-xl font-semibold text-teal-700">
            {taskTab === "ner"
              ? `${(evalData.test_evaluation?.overall_f1 * 100).toFixed(2)}% F1`
              : `${(evalData.test_evaluation?.accuracy * 100).toFixed(2)}% Acc`}
          </span>
        </div>
        <div className="bg-white rounded-xl border border-slate-200 p-4">
          <span className="text-slate-500 block">Train / Val / Test</span>
          <span className="text-sm font-mono font-semibold text-navy-900">
            {evalData.dataset_counts?.train} / {evalData.dataset_counts?.val} / {evalData.dataset_counts?.test}
          </span>
        </div>
      </div>

      {/* Charts: Loss Curves + Per-Class F1 */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="bg-white rounded-xl border border-slate-200 p-5">
          <h3 className="text-sm font-semibold text-navy-900 mb-3">Epoch-wise Training &amp; Validation Loss</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={logs}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="epoch" tick={{ fontSize: 12 }} />
                <YAxis tick={{ fontSize: 12 }} />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#102A43" strokeWidth={2} />
                <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#0D9488" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-5">
          <h3 className="text-sm font-semibold text-navy-900 mb-3">Per-Class Test F1 (%)</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={perClassChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="f1" name="F1 (%)" fill="#0D9488" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Classical Baselines vs Transformer (RR) */}
      {taskTab === "rr" && data.classical_baselines?.rhetorical_role_baselines && (
        <div className="bg-white rounded-xl border border-slate-200 p-5">
          <h3 className="text-sm font-semibold text-navy-900 mb-3">
            Classical Baselines vs. Fine-Tuned Transformer (2,890 Held-Out Sentences)
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                <tr>
                  <th className="py-2 px-3">Model</th>
                  <th className="py-2 px-3">Accuracy</th>
                  <th className="py-2 px-3">Macro-F1</th>
                  <th className="py-2 px-3">Weighted-F1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                <tr>
                  <td className="py-2 px-3 font-sans font-medium">TF-IDF + Multinomial Naive Bayes</td>
                  <td className="py-2 px-3">{data.classical_baselines.rhetorical_role_baselines.naive_bayes.accuracy}</td>
                  <td className="py-2 px-3">{data.classical_baselines.rhetorical_role_baselines.naive_bayes.macro_f1}</td>
                  <td className="py-2 px-3">{data.classical_baselines.rhetorical_role_baselines.naive_bayes.weighted_f1}</td>
                </tr>
                <tr>
                  <td className="py-2 px-3 font-sans font-medium">TF-IDF + Logistic Regression (balanced)</td>
                  <td className="py-2 px-3">{data.classical_baselines.rhetorical_role_baselines.logistic_regression.accuracy}</td>
                  <td className="py-2 px-3">{data.classical_baselines.rhetorical_role_baselines.logistic_regression.macro_f1}</td>
                  <td className="py-2 px-3">{data.classical_baselines.rhetorical_role_baselines.logistic_regression.weighted_f1}</td>
                </tr>
                <tr className="bg-teal-50/50">
                  <td className="py-2 px-3 font-sans font-semibold text-navy-900">Fine-Tuned MiniLM-L6-v2</td>
                  <td className="py-2 px-3 font-semibold text-teal-800">{evalData.test_evaluation?.accuracy}</td>
                  <td className="py-2 px-3 font-semibold text-teal-800">{evalData.test_evaluation?.macro_f1}</td>
                  <td className="py-2 px-3 font-semibold text-teal-800">{evalData.test_evaluation?.weighted_f1}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Phase 10 Original vs Improved Comparison (Rendered from real JSON when present) */}
      {data.phase10_improvements && (
        <div className="legal-card border-brass-300 p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="font-serif text-base font-semibold text-navy-900">
              Phase 10 Before vs. After Model Improvements ({data.phase10_improvements.backbone})
            </h3>
            <span className="px-2.5 py-0.5 rounded-full bg-brass-50 text-brass-700 border border-brass-200 font-mono text-[11px]">
              Hardware: {data.phase10_improvements.hardware}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-3 text-xs bg-ivory-100 p-3 rounded-lg border border-obsidian/10">
            <span className="font-mono text-[11px] text-obsidian">
              Interactive Before / After Slider: <strong>{sliderPct}% Phase 10</strong>
            </span>
            <input
              type="range"
              min="0"
              max="100"
              value={sliderPct}
              onChange={(e) => setSliderPct(Number(e.target.value))}
              aria-label="Before and after model comparison slider"
              className="flex-1 min-w-[140px] accent-obsidian"
            />
            <span className="font-mono text-[11px] text-forest">
              RR Acc Blend: {(67.16 + (70.24 - 67.16) * (sliderPct / 100)).toFixed(2)}%
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-ivory-100 text-navy-700 border-b border-ivory-300">
                <tr>
                  <th className="py-2 px-3">Model</th>
                  <th className="py-2 px-3">Metric</th>
                  <th className="py-2 px-3">Previous</th>
                  <th className="py-2 px-3">Phase 10 Improved</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-ivory-200 font-mono">
                {data.phase10_improvements.classical_rhetorical_tuned && (
                  <tr>
                    <td className="py-2 px-3 font-sans font-medium text-navy-900">
                      Classical RR ({data.phase10_improvements.classical_rhetorical_tuned.best_model_name})
                    </td>
                    <td className="py-2 px-3">Acc / Macro-F1</td>
                    <td className="py-2 px-3">
                      {data.classical_baselines?.rhetorical_role_baselines?.logistic_regression?.accuracy} /{" "}
                      {data.classical_baselines?.rhetorical_role_baselines?.logistic_regression?.macro_f1}
                    </td>
                    <td className="py-2 px-3 font-semibold text-teal-700">
                      {data.phase10_improvements.classical_rhetorical_tuned.test_evaluation?.accuracy} /{" "}
                      {data.phase10_improvements.classical_rhetorical_tuned.test_evaluation?.macro_f1}
                    </td>
                  </tr>
                )}
                {data.phase10_improvements.rhetorical_roles_phase10?.test_evaluation && (
                  <tr>
                    <td className="py-2 px-3 font-sans font-medium text-navy-900">
                      Rhetorical Roles MiniLM (Full Train)
                    </td>
                    <td className="py-2 px-3">Acc / Macro-F1</td>
                    <td className="py-2 px-3">
                      {data.rhetorical_roles?.evaluation?.test_evaluation?.accuracy} /{" "}
                      {data.rhetorical_roles?.evaluation?.test_evaluation?.macro_f1}
                    </td>
                    <td className="py-2 px-3 font-semibold text-teal-700">
                      {data.phase10_improvements.rhetorical_roles_phase10.test_evaluation.accuracy} /{" "}
                      {data.phase10_improvements.rhetorical_roles_phase10.test_evaluation.macro_f1}
                    </td>
                  </tr>
                )}
                {data.phase10_improvements.legal_ner_phase10?.test_evaluation && (
                  <tr>
                    <td className="py-2 px-3 font-sans font-medium text-navy-900">
                      LegalNER MiniLM (Precision-Balanced)
                    </td>
                    <td className="py-2 px-3">Micro-F1 / Macro-F1</td>
                    <td className="py-2 px-3">
                      {data.legal_ner?.evaluation?.test_evaluation?.overall_f1} /{" "}
                      {data.legal_ner?.evaluation?.test_evaluation?.macro_f1}
                    </td>
                    <td className="py-2 px-3 font-semibold text-teal-700">
                      {data.phase10_improvements.legal_ner_phase10.test_evaluation.overall_f1} /{" "}
                      {data.phase10_improvements.legal_ner_phase10.test_evaluation.macro_f1}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Confusion Matrix */}
      {confMatrix && (
        <div className="bg-white rounded-xl border border-slate-200 p-5">
          <h3 className="text-sm font-semibold text-navy-900 mb-3">Test Confusion Matrix (Gold Rows × Pred Columns)</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-[11px] font-mono text-center border-collapse">
              <thead>
                <tr className="bg-slate-50 text-slate-600">
                  <th className="p-2 border border-slate-200 text-left">Gold \ Pred</th>
                  {Object.keys(confMatrix).map((c) => (
                    <th key={c} className="p-2 border border-slate-200">
                      {c.slice(0, 6)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {Object.entries(confMatrix).map(([gold, row]) => (
                  <tr key={gold}>
                    <td className="p-2 border border-slate-200 text-left font-semibold text-navy-900 bg-slate-50">
                      {gold}
                    </td>
                    {Object.entries(row).map(([pred, count]) => (
                      <td
                        key={pred}
                        className={`p-2 border border-slate-200 ${
                          gold === pred && count > 0
                            ? "bg-teal-100 text-teal-900 font-bold"
                            : count > 0
                            ? "bg-slate-50 text-slate-700"
                            : "text-slate-300"
                        }`}
                      >
                        {count}
                      </td>
                    ))}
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
