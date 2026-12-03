import React, { useState } from "react";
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
import { FlaskConical, Loader2, AlertCircle } from "lucide-react";
import { api } from "../api/client";
import { ENTITY_COLORS, ROLE_COLORS } from "../components/StatusBadge";
import { usePreferences } from "../context/PreferencesContext";
import { LegalLoadingState, ModeExplainer } from "../components/MotionPrimitives";

export default function NLPLaboratoryPage() {
  const { t } = useTranslation();
  const { isSimple } = usePreferences();

  const [text, setText] = useState(
    "The Supreme Court of India interpreted Section 482 CrPC and Article 21 in New Delhi on 14 August 2023."
  );
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const runLab = async (e) => {
    if (e) e.preventDefault();
    if (!text.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.nlpLab({ text: text.trim(), include_embeddings: true });
      setData(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const roleChartData = data?.rhetorical_role?.role_distribution
    ? Object.entries(data.rhetorical_role.role_distribution).map(([role, prob]) => ({
        role,
        probability: Number((prob * 100).toFixed(2)),
      }))
    : [];

  const embChartData = data?.embedding?.preview_first_16
    ? data.embedding.preview_first_16.map((val, idx) => ({
        dim: `d${idx}`,
        value: val,
      }))
    : [];

  const bowData = data?.bow_tfidf_preview || [];

  return (
    <div className="space-y-5">
      <ModeExplainer
        simpleText={t("lab.simpleExplainer")}
        technicalText={t("lab.techExplainer")}
      />

      <form onSubmit={runLab} className="legal-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-serif text-base font-semibold text-navy-900">{t("lab.title")}</h2>
            <p className="text-xs text-navy-600">
              {isSimple
                ? "Tokenization · Lemmatization · Grammar · Keyword Weights · Embeddings"
                : "legal_tokenize() · spaCy Morphosyntax · BoW/TF · LegalNER · 384-d SBERT"}
            </p>
          </div>
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-navy-900 hover:bg-navy-800 text-brass-200 text-xs font-semibold disabled:opacity-60 transition-colors"
          >
            {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FlaskConical className="w-3.5 h-3.5" />}
            <span>{t("lab.runBtn")}</span>
          </button>
        </div>

        <textarea
          rows={3}
          value={text}
          onChange={(e) => setText(e.target.value)}
          className="w-full rounded-lg border border-ivory-300 bg-ivory-50/50 px-3.5 py-2.5 text-sm text-navy-900 focus:outline-none focus:ring-2 focus:ring-brass-400/50"
        />
      </form>

      {loading && <LegalLoadingState message={t("lab.loading")} />}

      {error && (
        <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex items-center gap-2">
          <AlertCircle className="w-4 h-4" />
          <span>{error}</span>
        </div>
      )}

      {data && !loading && (
        <div className="space-y-5">
          {/* Step 1 & Step 4 */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="legal-card p-5 space-y-3">
              <h3 className="font-serif text-base font-semibold text-navy-900">{t("lab.step1")}</h3>
              <p className="text-xs text-navy-600">
                {isSimple
                  ? "Preserves legal references like Section 482 as unified tokens alongside individual sub-words."
                  : "NFKC normalization + compound regex binding (section_482, article_21) + sub-token emission."}
              </p>
              <div className="flex flex-wrap gap-1.5">
                {(data.legal_tokens || []).map((tok, i) => (
                  <span
                    key={i}
                    className="px-2 py-0.5 rounded bg-navy-50 text-navy-800 border border-navy-200 font-mono text-xs"
                  >
                    {tok}
                  </span>
                ))}
              </div>
            </div>

            <div className="legal-card p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="font-serif text-base font-semibold text-navy-900">{t("lab.step4")}</h3>
                {data.rhetorical_role?.predicted_role && (
                  <span
                    className={`px-2.5 py-0.5 rounded-full border text-xs font-semibold ${
                      ROLE_COLORS[data.rhetorical_role.predicted_role] || ROLE_COLORS.PROCEDURAL
                    }`}
                  >
                    {data.rhetorical_role.predicted_role}
                  </span>
                )}
              </div>
              <div className="flex flex-wrap gap-1.5">
                {(data.ner || []).map((e, i) => (
                  <span
                    key={i}
                    className={`px-2.5 py-1 rounded border text-xs ${
                      ENTITY_COLORS[e.label] || ENTITY_COLORS.DATE
                    }`}
                  >
                    <strong>{e.text}</strong>{" "}
                    <span className="font-mono text-[10px]">({e.label})</span>
                  </span>
                ))}
                {!data.ner?.length && <span className="text-xs text-navy-400">No NER entities detected.</span>}
              </div>
            </div>
          </div>

          {/* Step 2: POS & Dependency Table */}
          <div className="legal-card p-5 space-y-3">
            <h3 className="font-serif text-base font-semibold text-navy-900">{t("lab.step2")}</h3>
            <div className="overflow-x-auto max-h-72">
              <table className="w-full text-xs text-left">
                <thead className="bg-ivory-100 text-navy-700 border-b border-ivory-300 sticky top-0">
                  <tr>
                    <th className="py-2 px-3">Token</th>
                    <th className="py-2 px-3">Lemma</th>
                    <th className="py-2 px-3">POS</th>
                    <th className="py-2 px-3">Fine Tag</th>
                    <th className="py-2 px-3">Dependency</th>
                    <th className="py-2 px-3">Head</th>
                    <th className="py-2 px-3">Stopword</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-ivory-200 font-mono">
                  {(data.spacy_tokens || []).map((tok, i) => (
                    <tr key={i} className="hover:bg-ivory-100/60">
                      <td className="py-1.5 px-3 font-semibold text-navy-900">{tok.text}</td>
                      <td className="py-1.5 px-3 text-teal-700">{tok.lemma}</td>
                      <td className="py-1.5 px-3">{tok.pos}</td>
                      <td className="py-1.5 px-3 text-navy-500">{tok.tag}</td>
                      <td className="py-1.5 px-3 text-brass-700">{tok.dep}</td>
                      <td className="py-1.5 px-3 text-navy-600">{tok.head || "—"}</td>
                      <td className="py-1.5 px-3">{tok.is_stop ? "yes" : "no"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Step 3 & Step 4b & Step 5 Charts */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            <div className="legal-card p-5">
              <h3 className="font-serif text-sm font-semibold text-navy-900 mb-3">{t("lab.step3")}</h3>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={bowData} layout="vertical">
                    <CartesianGrid strokeDasharray="3 3" stroke="#e8dec9" />
                    <XAxis type="number" tick={{ fontSize: 11 }} />
                    <YAxis dataKey="term" type="category" width={90} tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Bar dataKey="tf_count" name="Count" fill="#C59B27" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="legal-card p-5">
              <h3 className="font-serif text-sm font-semibold text-navy-900 mb-3">
                Rhetorical Role Probabilities (%)
              </h3>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={roleChartData} layout="vertical">
                    <CartesianGrid strokeDasharray="3 3" stroke="#e8dec9" />
                    <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 11 }} />
                    <YAxis dataKey="role" type="category" width={85} tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Bar dataKey="probability" fill="#0D9488" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="legal-card p-5">
              <div className="flex items-center justify-between mb-3">
                <h3 className="font-serif text-sm font-semibold text-navy-900">{t("lab.step5")}</h3>
                <span className="font-mono text-[10px] text-navy-500">
                  L2: {data.embedding?.l2_norm}
                </span>
              </div>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={embChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e8dec9" />
                    <XAxis dataKey="dim" tick={{ fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Bar dataKey="value" fill="#102A43" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
