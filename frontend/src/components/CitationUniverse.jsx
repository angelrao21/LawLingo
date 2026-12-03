import React, { useEffect, useState } from "react";
import { ArrowRight, GitBranch, ZoomIn, ZoomOut, RotateCcw } from "lucide-react";
import { api } from "../api/client";

export default function CitationUniverse({ onOpenCaseInWorkspace }) {
  const [graph, setGraph] = useState(null);
  const [yearFilter, setYearFilter] = useState("ALL");
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [selectedNode, setSelectedNode] = useState(null);
  const [hoveredNode, setHoveredNode] = useState(null);

  const loadNetwork = (caseId = "2024_INSC_7") => {
    api
      .getCitationNetwork(caseId, 24)
      .then((res) => {
        setGraph(res);
        setSelectedNode(res.nodes?.[0] || null);
      })
      .catch(() => {});
  };

  useEffect(() => {
    loadNetwork("2024_INSC_7");
  }, []);

  const allNodes = graph?.nodes || [];
  const filteredNodes =
    yearFilter === "ALL"
      ? allNodes
      : allNodes.filter((n, idx) => idx === 0 || String(n.year || n.id).includes(yearFilter));
  const visibleIds = new Set(filteredNodes.map((n) => n.id));
  const filteredEdges = (graph?.edges || []).filter(
    (e) => visibleIds.has(e.source) && visibleIds.has(e.target)
  );

  const width = 680;
  const height = 380;
  const cx = width / 2;
  const cy = height / 2;
  const posMap = {};
  filteredNodes.forEach((n, idx) => {
    if (idx === 0) {
      posMap[n.id] = { x: cx, y: cy };
    } else {
      const angle = ((idx - 1) / Math.max(1, filteredNodes.length - 1)) * Math.PI * 2;
      const r = 135;
      posMap[n.id] = { x: cx + r * Math.cos(angle), y: cy + r * Math.sin(angle) };
    }
  });

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      <div className="lg:col-span-8 editorial-panel p-4 space-y-3 bg-obsidian text-ivory-100 border-gold/25">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex items-center gap-2">
            <GitBranch className="w-4 h-4 text-gold" />
            <span className="font-mono text-gold">
              Real Corpus Citation Graph ({filteredNodes.length} nodes · {filteredEdges.length} edges)
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {["ALL", "2023", "2024", "2025"].map((yr) => (
              <button
                key={yr}
                type="button"
                onClick={() => setYearFilter(yr)}
                className={`px-2 py-1 rounded text-[11px] font-mono ${
                  yearFilter === yr ? "bg-gold text-obsidian font-semibold" : "bg-forest text-ivory-200"
                }`}
              >
                {yr}
              </button>
            ))}
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(1.8, z + 0.2))}
              aria-label="Zoom in"
              className="p-1.5 rounded bg-forest text-ivory-200 hover:text-gold"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.7, z - 0.2))}
              aria-label="Zoom out"
              className="p-1.5 rounded bg-forest text-ivory-200 hover:text-gold"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                setZoom(1);
                setPan({ x: 0, y: 0 });
              }}
              aria-label="Reset view"
              className="p-1.5 rounded bg-forest text-ivory-200 hover:text-gold"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        <div className="relative rounded-xl bg-forest/70 border border-gold/20 overflow-hidden">
          <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-80 sm:h-96 select-none">
            <g transform={`translate(${cx + pan.x}, ${cy + pan.y}) scale(${zoom}) translate(${-cx}, ${-cy})`}>
              {filteredEdges.map((e, i) => {
                const s = posMap[e.source];
                const t = posMap[e.target];
                if (!s || !t) return null;
                return (
                  <line
                    key={i}
                    x1={s.x}
                    y1={s.y}
                    x2={t.x}
                    y2={t.y}
                    stroke="#C9B58A"
                    strokeOpacity="0.35"
                    strokeWidth="1.3"
                  />
                );
              })}

              {filteredNodes.map((n, idx) => {
                const p = posMap[n.id];
                const isSelected = selectedNode?.id === n.id;
                return (
                  <g
                    key={n.id}
                    onClick={() => setSelectedNode(n)}
                    onMouseEnter={() => setHoveredNode(n)}
                    onMouseLeave={() => setHoveredNode(null)}
                    className="cursor-pointer"
                  >
                    <circle
                      cx={p.x}
                      cy={p.y}
                      r={idx === 0 ? 15 : isSelected ? 11 : 8}
                      fill={idx === 0 ? "#C9B58A" : isSelected ? "#F2EDE1" : "#20251E"}
                      stroke="#C9B58A"
                      strokeWidth={isSelected ? "2.4" : "1.5"}
                    />
                    <text
                      x={p.x}
                      y={p.y + (idx === 0 ? 28 : 20)}
                      textAnchor="middle"
                      fontSize="9.5"
                      fontFamily="monospace"
                      fill="#F2EDE1"
                    >
                      {n.id}
                    </text>
                  </g>
                );
              })}
            </g>
          </svg>

          {hoveredNode && (
            <div className="absolute top-3 left-3 px-3 py-1.5 rounded-lg bg-obsidian/95 border border-gold/40 text-[11px] text-ivory-100 pointer-events-none max-w-xs">
              <div className="font-mono text-gold">{hoveredNode.id}</div>
              <div className="truncate">{hoveredNode.label || hoveredNode.title}</div>
            </div>
          )}
        </div>
      </div>

      {/* Selected Case Detail */}
      <div className="lg:col-span-4 editorial-panel p-5 space-y-4">
        <div className="text-xs font-mono uppercase tracking-wider text-gold-dark">
          Selected Precedent Node
        </div>
        {selectedNode ? (
          <div className="space-y-3">
            <h3 className="font-serif text-lg font-semibold text-obsidian">
              {selectedNode.label || selectedNode.title || selectedNode.id}
            </h3>
            <div className="text-xs font-mono text-forest/80 space-y-1">
              <div>ID: {selectedNode.id}</div>
              {selectedNode.year && <div>Year: {selectedNode.year}</div>}
            </div>
            <div className="flex flex-wrap gap-2 pt-2">
              <button
                type="button"
                onClick={() => loadNetwork(selectedNode.id)}
                className="px-3 py-1.5 rounded-lg border border-obsidian/20 bg-ivory-100 hover:border-gold text-xs font-medium text-obsidian"
              >
                Re-center Graph
              </button>
              {onOpenCaseInWorkspace && (
                <button
                  type="button"
                  onClick={() => onOpenCaseInWorkspace(selectedNode.id)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-obsidian hover:bg-forest text-gold text-xs font-semibold"
                >
                  <span>Open in AI Workspace</span>
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          </div>
        ) : (
          <p className="text-xs text-forest/70">Click any node in the graph to inspect citations.</p>
        )}
      </div>
    </div>
  );
}
