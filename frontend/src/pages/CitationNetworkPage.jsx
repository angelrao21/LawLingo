import React, { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { GitBranch, Search, Loader2, AlertCircle } from "lucide-react";
import { api } from "../api/client";
import { ModeExplainer } from "../components/MotionPrimitives";

export default function CitationNetworkPage({ onOpenCase }) {
  const { t } = useTranslation();
  const [caseIdInput, setCaseIdInput] = useState("2024_INSC_7");
  const [graph, setGraph] = useState(null);
  const [selectedNode, setSelectedNode] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const loadGraph = async (targetId = caseIdInput) => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getCitationNetwork(targetId.trim(), 30);
      setGraph(res);
      setSelectedNode(res.nodes?.[0] || null);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadGraph("2024_INSC_7");
  }, []);

  const nodes = graph?.nodes || [];
  const edges = graph?.edges || [];

  // Deterministic radial layout centered on first node
  const width = 680;
  const height = 360;
  const cx = width / 2;
  const cy = height / 2;
  const posMap = {};
  nodes.forEach((n, idx) => {
    if (idx === 0) {
      posMap[n.id] = { x: cx, y: cy };
    } else {
      const angle = ((idx - 1) / Math.max(1, nodes.length - 1)) * 2 * Math.PI;
      const radius = 135;
      posMap[n.id] = {
        x: cx + radius * Math.cos(angle),
        y: cy + radius * Math.sin(angle),
      };
    }
  });

  return (
    <div className="space-y-5">
      <ModeExplainer
        simpleText={t("citations.simpleExplainer")}
        technicalText={t("citations.techExplainer")}
      />
      <div className="legal-card p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs">
          <GitBranch className="w-4 h-4 text-brass-600" />
          <span className="font-serif font-semibold text-sm text-navy-900">{t("citations.title")}</span>
          {graph && (
            <span className="text-slate-500 font-mono">
              ({graph.node_count} nodes • {graph.edge_count} edges)
            </span>
          )}
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            loadGraph(caseIdInput);
          }}
          className="flex items-center gap-2"
        >
          <input
            type="text"
            value={caseIdInput}
            onChange={(e) => setCaseIdInput(e.target.value)}
            placeholder="e.g. 2024_INSC_7"
            className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-mono text-slate-800"
          />
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-teal-600 hover:bg-teal-700 text-white text-xs font-medium"
          >
            {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Search className="w-3.5 h-3.5" />}
            <span>Inspect Case</span>
          </button>
        </form>
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex items-center gap-2">
          <AlertCircle className="w-4 h-4" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        <div className="lg:col-span-2 bg-white rounded-xl border border-slate-200 p-4 overflow-x-auto">
          <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-80 bg-slate-50 rounded-lg border border-slate-100">
            {edges.map((e, i) => {
              const p1 = posMap[e.source];
              const p2 = posMap[e.target];
              if (!p1 || !p2) return null;
              return (
                <line
                  key={i}
                  x1={p1.x}
                  y1={p1.y}
                  x2={p2.x}
                  y2={p2.y}
                  stroke="#94a3b8"
                  strokeWidth="1.5"
                  strokeDasharray="3 2"
                />
              );
            })}
            {nodes.map((n, idx) => {
              const p = posMap[n.id];
              const isSelected = selectedNode?.id === n.id;
              const isCenter = idx === 0;
              return (
                <g
                  key={n.id}
                  onClick={() => setSelectedNode(n)}
                  className="cursor-pointer"
                >
                  <circle
                    cx={p.x}
                    cy={p.y}
                    r={isCenter ? 20 : 14}
                    fill={isCenter ? "#0B192C" : isSelected ? "#0D9488" : "#ffffff"}
                    stroke={isCenter ? "#0D9488" : "#0B192C"}
                    strokeWidth="2"
                  />
                  <text
                    x={p.x}
                    y={p.y + (isCenter ? 34 : 26)}
                    textAnchor="middle"
                    className="text-[10px] font-mono fill-slate-700"
                  >
                    {n.id}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-4 space-y-3 text-xs">
          <h3 className="font-semibold text-navy-900">Node &amp; Citation Inspector</h3>
          {selectedNode ? (
            <div className="p-3 rounded-lg bg-slate-50 border border-slate-200 space-y-2">
              <div className="font-mono font-semibold text-navy-900">{selectedNode.id}</div>
              <div className="text-slate-500">Type: {selectedNode.type}</div>
              <div className="flex gap-2 pt-1">
                <button
                  onClick={() => loadGraph(selectedNode.id)}
                  className="px-2.5 py-1 rounded bg-navy-900 text-white text-[11px]"
                >
                  Center Graph
                </button>
                {onOpenCase && (
                  <button
                    onClick={() => onOpenCase(selectedNode.id)}
                    className="px-2.5 py-1 rounded bg-teal-600 text-white text-[11px]"
                  >
                    Open Full Text
                  </button>
                )}
              </div>
            </div>
          ) : (
            <p className="text-slate-400">Click any node in the graph.</p>
          )}

          <div className="space-y-1.5 max-h-52 overflow-y-auto">
            {edges.map((e, i) => (
              <div key={i} className="p-2 rounded bg-slate-50 border border-slate-100 font-mono text-[11px]">
                {e.source} → <span className="text-teal-700 font-semibold">{e.target}</span>
              </div>
            ))}
            {!edges.length && <p className="text-slate-400">No intra-corpus directed edges for this case.</p>}
          </div>
        </div>
      </div>
    </div>
  );
}
