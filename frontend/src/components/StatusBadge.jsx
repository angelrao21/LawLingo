import React from "react";
import { CheckCircle2, AlertTriangle, WifiOff } from "lucide-react";

export function ExecutionModeBadge({ mode }) {
  if (mode === "live_llm") {
    return (
      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-emerald-50 text-emerald-700 border border-emerald-200">
        <CheckCircle2 className="w-3 h-3" />
        Live LLM
      </span>
    );
  }
  if (mode === "partial_live_with_fallback") {
    return (
      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-amber-50 text-amber-700 border border-amber-200">
        <AlertTriangle className="w-3 h-3" />
        Partial Live + Fallback
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-slate-100 text-slate-700 border border-slate-200">
      <WifiOff className="w-3 h-3" />
      Offline Fallback
    </span>
  );
}

export const ROLE_COLORS = {
  FACTS: "bg-sky-50 text-sky-800 border-sky-200",
  ISSUES: "bg-amber-50 text-amber-800 border-amber-200",
  ARGUMENTS: "bg-indigo-50 text-indigo-800 border-indigo-200",
  EVIDENCE: "bg-cyan-50 text-cyan-800 border-cyan-200",
  REASONING: "bg-teal-50 text-teal-800 border-teal-200",
  DECISION: "bg-emerald-50 text-emerald-800 border-emerald-200",
  PROCEDURAL: "bg-slate-100 text-slate-700 border-slate-200",
};

export const ENTITY_COLORS = {
  PERSON: "bg-blue-50 text-blue-800 border-blue-200",
  ORGANIZATION: "bg-purple-50 text-purple-800 border-purple-200",
  LOCATION: "bg-emerald-50 text-emerald-800 border-emerald-200",
  COURT: "bg-navy-50 text-navy-800 border-navy-200",
  STATUTE: "bg-amber-50 text-amber-800 border-amber-200",
  SECTION: "bg-teal-50 text-teal-800 border-teal-200",
  CASE_CITATION: "bg-rose-50 text-rose-800 border-rose-200",
  DATE: "bg-slate-100 text-slate-700 border-slate-200",
};
